"""Compare full-image and object-local SAM3 on frozen, fully reviewed scene layers."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import platform
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.affinity import affine_transform
from shapely.geometry import mapping
from shapely.ops import transform

from ..imagery import ImageryWindow
from ..pipeline import PipelineConfig, _building_footprints, build_segmenter
from ..sam3 import Sam3TextSegmenter
from ..sam3_local import refine_proposal
from ..scene_batch import signature
from ..scene_confidence import geographic
from ..scene_evaluation import evaluate_objects, polygon, ratio, summarize
from ..scene_experiment import digest, frozen_layers, model_fingerprint
from ..scene_extract import PROMPTS, extract_objects
from ..scene_training import atomic_json

ARMS = ('whole_image', 'local_with_fallback', 'local_supported_only')
OPTIONS = {'threshold': .45, 'max_proposals': 80}
TOLERANCES_M = (.25, .5, 1.)


class RecordedProposals:
    """Replay both arms through the scene extractor on the original full image."""
    def __init__(self, proposals, prompt, size):
        self.items, self.prompt, self.size = proposals, prompt, size

    def encode_image(self, image):
        return None

    def proposals(self, features, prompt, image_size, **options):
        if prompt != self.prompt or image_size != self.size or options != OPTIONS:
            raise ValueError('Scene detector settings differ from the recorded proposals')
        return self.items


def score(predictions, references, frame):
    metrics = evaluate_objects(predictions, references)
    # Transform both axes, including rotation and shear, before applying ground distances.
    coeffs = [*frame[:2, 0], *frame[:2, 1], *frame[2]]
    predicted = {o['id']: o for o in predictions}
    checked = {o['id']: o for o in references}
    for match in metrics['matches']:
        p = affine_transform(polygon(predicted[match['prediction_id']]), coeffs)
        r = affine_transform(polygon(checked[match['reference_id']]), coeffs)
        match['area_error_m2'] = p.area - r.area
        boundary = {}
        for tolerance in TOLERANCES_M:
            precision = p.boundary.intersection(r.boundary.buffer(tolerance)).length / p.length
            recall = r.boundary.intersection(p.boundary.buffer(tolerance)).length / r.length
            boundary[str(tolerance)] = 2 * precision * recall / (precision + recall) if precision + recall else 0.
        match['boundary_f1'] = boundary
    return metrics


def tile_baselines(image, frame, cfg, building_detector, sam3, features, encode_seconds):
    """Run the map's two building paths on identical pixels, before OSM or tile quantisation."""
    scales = np.linalg.svd(frame[:2], compute_uv=False)
    if not np.isclose(scales[0], scales[1], rtol=.01):
        raise ValueError('Map inference requires square ground pixels')
    # The tile-local grid is temporary. Recover native pixels before applying
    # the scene's actual geographic transform. No slippy-map location is inferred.
    side = max(image.size)
    window = ImageryWindow(image=image, z=0, x=0, y=0, imagery_zoom=0, out_px=side, margin_px=0,
                           scale=1., base_px=side, tile_span_meters=side * np.sqrt(np.prod(scales)))
    started = time.perf_counter()
    mask = building_detector.segment(image)
    dino_seconds = time.perf_counter() - started
    predictions, timings = {}, {}
    for name, model in [('map_a0_dino', None), ('map_a1_dino_sam3', sam3)]:
        started = time.perf_counter()
        footprints, _ = _building_footprints(cfg, window, mask, None, model, features)
        timings[name] = dino_seconds + time.perf_counter() - started + (encode_seconds if model is not None else 0.)
        predictions[name] = []
        for i, footprint in enumerate(footprints):
            native = transform(window.local_to_pixel, footprint.geometry)
            predictions[name].append({'id': f'{name}-{i}', 'kind': 'building',
                                      'ring': list(native.exterior.coords)[:-1],
                                      'holes': [list(h.coords)[:-1] for h in native.interiors]})
    return predictions, timings


def compare_image(image, row, kind, segmenter, padding, *, map_config=None, building_detector=None):
    frame = np.asarray(row['pixel_to_meters'], dtype=float)
    if frame.shape != (3, 2) or not np.isfinite(frame).all() or abs(np.linalg.det(frame[:2])) < 1e-12:
        raise ValueError('Invalid native pixel-to-metre transform')
    prompt = PROMPTS[kind]
    started = time.perf_counter()
    features = segmenter.encode_image(image)
    encode_seconds = time.perf_counter() - started
    whole = segmenter.proposals(features, prompt, image.size, **OPTIONS)
    whole_seconds = time.perf_counter() - started
    local, supported, decisions = [], [], []
    started = time.perf_counter()
    for index, seed in enumerate(whole):
        proposal, decision = refine_proposal(image, seed, segmenter, prompt, padding=padding, **OPTIONS)
        local.append(proposal)
        if decision['status'] == 'matched':
            supported.append(proposal)
        decisions.append({**decision, 'seed_index': index, 'seed_score': seed.score})
    extra_seconds = time.perf_counter() - started
    result = {'decisions': decisions, 'detector_seconds': {'whole_image': whole_seconds,
              'local_with_fallback': whole_seconds + extra_seconds}, 'arms': {}}
    # References enter only here. No checked outline, stored seed or CRM feature can prompt the model.
    references = [o for o in row['reference'] if o['kind'] == kind]
    for arm, proposals in zip(ARMS, (whole, local, supported), strict=True):
        objects, _ = extract_objects(image, row['image_sha256'], frame,
                                     RecordedProposals(proposals, prompt, image.size), kinds=[kind])
        predictions = [{k: obj[k] for k in ('id', 'kind', 'ring', 'holes', 'score') if k in obj} for obj in objects]
        result['arms'][arm] = {'predictions': predictions, 'metrics': score(predictions, references, frame)}
    if kind == 'building' and building_detector is not None:
        mapped, timings = tile_baselines(image, frame, map_config, building_detector, segmenter, features, encode_seconds)
        result['map_pipeline_seconds'] = timings
        for name, predictions in mapped.items():
            result['arms'][name] = {'predictions': predictions, 'metrics': score(predictions, references, frame)}
    return result


def summary(results):
    scores = {}
    for arm in results[0]['arms']:
        layers = [{**r['arms'][arm]['metrics'], 'spatial_group': r['spatial_group']} for r in results]
        metrics = summarize(layers)
        matches = [m for layer in layers for m in layer['matches']]
        # Each missed reference contributes zero. Extras are visible in instance precision.
        metrics['boundary_f1_per_reference'] = {
            str(t): ratio(sum(m['boundary_f1'][str(t)] for m in matches), metrics['references']) for t in TOLERANCES_M}
        metrics['instance_f1'] = ratio(2 * metrics['matched'], metrics['predictions'] + metrics['references'])
        for timing in ('detector_seconds', 'map_pipeline_seconds'):
            if arm in results[0].get(timing, {}):
                times = [r[timing][arm] for r in results]
                metrics[timing] = {f'p{q}': float(np.percentile(times, q)) for q in (50, 95)}
        scores[arm] = metrics
    return {'scores': scores, 'crop_decisions': dict(Counter(d['status'] for r in results for d in r['decisions']))}


def run(dataset, layers, models_dir, out, root, padding, tile_model=None):
    selected = []
    for name in dict.fromkeys(layers):
        kind, split = name.split('/')
        dataset_version, pairs = frozen_layers(dataset, kind)
        group = [(name, kind, layer, row) for layer, row in pairs if layer['split'] == split]
        if not group:
            raise ValueError(f'No fully reviewed layers for {name} in {dataset_version}')
        selected.extend(group)
    ml = Path(__file__).resolve().parents[1]
    sources = [Path(__file__), *(ml / (name + '.py') for name in (
        'sam3_local', 'sam3', 'scene_experiment', 'scene_evaluation', 'scene_extract', 'segmentation',
        'roof_surface', 'roof_assembly', 'roof_boundary', 'scene_confidence', 'tiles'))]
    map_config = None
    if tile_model is not None:
        if not any(kind == 'building' for _, kind, _, _ in selected):
            raise ValueError('--tile-model requires a building layer')
        map_config = PipelineConfig(seg_model=tile_model, require_models=True, use_osm=False)
        sources += [ml / (name + '.py') for name in ('pipeline', 'presets', 'imagery', 'footprints', 'roof')]
    config = {'version': 1, 'dataset_version': dataset_version, 'layers': list(dict.fromkeys(layers)),
              'cases': [{'layer': name, **{k: layer[k] for k in ('scene_id', 'split', 'spatial_group', 'revision',
                        'image_sha256', 'model_signature')}} for name, _, layer, _ in selected],
              'padding_each_side': padding, 'minimum_mask_iou': .5, 'prompts': {k: PROMPTS[k] for _, k, _, _ in selected},
              **OPTIONS, 'models': model_fingerprint(models_dir), 'code': {p.name: digest(p) for p in sources},
              'provider': 'CPUExecutionProvider', 'machine': platform.machine(), 'platform': platform.platform(),
              'packages': {p: version(p) for p in ('onnxruntime', 'numpy', 'Pillow', 'shapely', 'scipy', 'tokenizers')}}
    if map_config:
        config['map_baselines'] = {'preset': map_config.seg_preset, 'model_sha256': digest(tile_model),
                                   'sam3_prompt': map_config.sam3_prompt, 'minimum_area_m2': map_config.min_area_m2}
    run_id = signature(config)[:16]
    directory = out / run_id
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Cached experiment configuration differs')
    atomic_json(config_path, config)
    results, features, engine, building_detector = [], [], None, None
    for name, kind, layer, row in selected:
        image_bytes = (root / row['image_path']).read_bytes()
        if hashlib.sha256(image_bytes).hexdigest() != row['image_sha256']:
            raise ValueError(f'Image hash mismatch for {row["scene_id"]}')
        path = directory / f'{kind}-{row["scene_id"]}.json'
        if path.exists():
            result = json.loads(path.read_text())
            if (result['run_id'] != run_id or result['layer'] != name or
                    any(result[k] != layer[k] for k in ('scene_id', 'image_sha256', 'split', 'spatial_group', 'revision'))):
                raise ValueError(f'Cached result belongs to another input: {path}')
        else:
            if engine is None:
                engine = Sam3TextSegmenter(models_dir, providers=[config['provider']])
            if kind == 'building' and map_config and building_detector is None:
                building_detector = build_segmenter(map_config, providers=[config['provider']])
            with Image.open(io.BytesIO(image_bytes)) as source:
                image = source.convert('RGB')
            if image.size != (row['image_width'], row['image_height']):
                raise ValueError(f'Image dimensions mismatch for {row["scene_id"]}')
            result = {**compare_image(image, row, kind, engine, padding, map_config=map_config,
                                      building_detector=building_detector), 'run_id': run_id, 'layer': name,
                      **{k: layer[k] for k in ('scene_id', 'image_sha256', 'split', 'spatial_group', 'revision')}}
            if kind == 'building' and building_detector is not None:
                result['map_detector_providers'] = building_detector.session.get_providers()
            atomic_json(path, result)
        results.append(result)
        for arm, values in result['arms'].items():
            for obj in values['predictions']:
                features.append({'type': 'Feature', 'geometry': mapping(geographic(obj, row)),
                                 'properties': {'run_id': run_id, 'scene_id': row['scene_id'], 'arm': arm,
                                                'kind': kind, 'object_id': obj['id'], 'reviewed': False}})
        print(f'{len(results)}/{len(selected)} {name} {row["scene_id"]}', flush=True)
    report = {'run_id': run_id, 'dataset_version': dataset_version,
              'layers': {name: summary([r for r in results if r['layer'] == name]) for name in dict.fromkeys(layers)},
              'boundary_metric': 'Macro boundary F1 in the scene metre frame per checked reference. Misses score zero.',
              'timing': 'Detector seconds include CPU SAM3 encoding and decoding. Map seconds also include DINO and footprint processing. Both exclude loading and scoring.',
              'scope': 'Detector-only experiment on checked scene layers. Supported-only withholds every uncorroborated seed.'}
    atomic_json(directory / 'map.geojson', {'type': 'FeatureCollection', 'features': features})
    atomic_json(directory / 'report.json', report)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--layer', action='append', required=True,
                        choices=[f'{k}/{s}' for k in PROMPTS for s in ('train', 'validation')])
    parser.add_argument('--padding', type=float, default=.15, help='Extra context on each side of the longest seed dimension')
    parser.add_argument('--models-dir', type=Path, default=Path('scripts/ml/models/sam3'))
    parser.add_argument('--tile-model', type=Path, help='Also compare A0/A1 on building layers using these DINOv3 building weights')
    parser.add_argument('--out', type=Path, default=Path('.run/local-refinement'))
    parser.add_argument('--root', type=Path, default=Path('.'))
    args = parser.parse_args()
    if not 0 < args.padding <= 1:
        parser.error('--padding must be positive and at most 1')
    lock = args.root / 'data/scenes/.extraction.lock'
    with lock.open('r' if lock.exists() else 'a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(75, 'Another extraction is running. Retry when it finishes.\n')
        directory = run(args.dataset, args.layer, args.models_dir, args.out, args.root, args.padding, args.tile_model)
        print(directory / 'report.json')


if __name__ == '__main__':
    main()
