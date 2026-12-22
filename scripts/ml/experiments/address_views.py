"""Freeze fresh roof and object detections on registered aerial views of an address."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import re
import sqlite3
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from ..clahe_detector_experiment import wgs84_to_pixels
from ..pipeline import PipelineConfig, build_segmenter
from ..sam3 import Sam3Proposal, Sam3TextSegmenter
from ..scene_batch import signature
from ..scene_experiment import digest, model_fingerprint
from ..scene_extract import PROMPTS
from ..scene_training import atomic_json
from .local_refinement import OPTIONS, tile_baselines


def address_window(size, pin, frame, width_m):
    """Square in native pixels, shifted inside the frame. A pin outside cannot identify this view."""
    width, height = size
    x, y = pin
    if not (0 <= x < width and 0 <= y < height and np.isfinite(width_m) and width_m > 0):
        raise ValueError('Expected an address pin inside the image and a positive field of view')
    scales = np.linalg.svd(np.asarray(frame)[:2], compute_uv=False)
    if not np.isfinite(scales).all() or min(scales) <= 0 or not np.isclose(*scales, rtol=.01):
        raise ValueError('A ground-sized square needs near-square ground pixels')
    side = min(width, height, max(1, round(width_m / np.sqrt(np.prod(scales)))))
    left = min(max(round(x - side / 2), 0), width - side)
    top = min(max(round(y - side / 2), 0), height - side)
    return left, top, left + side, top + side


def native_mask(mask, turns, crop, size):
    """Undo the quarter turn on the crop grid, then place its pixels in the source frame."""
    left, top, right, bottom = crop
    restored = np.rot90(mask, -turns)
    if restored.shape != (bottom - top, right - left):
        raise ValueError('Decoded mask has a different pixel grid')
    full = np.zeros(size[::-1], dtype=bool)
    full[top:bottom, left:right] = restored
    return full


def proposal_from_mask(mask, score):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError('Empty detector mask')
    height, width = mask.shape
    return Sam3Proposal(mask, float(score), (float(xs.min() / width), float(ys.min() / height),
                        float((xs.max() + 1) / width), float((ys.max() + 1) / height)))


def load_view(directory, name):
    record = json.loads((directory / f'{name}.json').read_text())
    path = directory / f'{name}.npz'
    if record['case_id'] != directory.name or record['masks_sha256'] != digest(path):
        raise ValueError('Cached masks do not belong to the recorded view')
    width = record['size'][0]
    with np.load(path, allow_pickle=False) as packed:
        return {kind: [proposal_from_mask(mask, confidence) for mask, confidence in zip(
                    np.unpackbits(packed[kind], axis=-1, count=width).astype(bool), scores, strict=True)]
                for kind, scores in record['scores'].items()}


def capture_view(directory, name, image, crop, turns, kinds, engine, frame, dino, cfg):
    record_path = directory / f'{name}.json'
    if record_path.exists():
        load_view(directory, name)
        return
    started = time.perf_counter()
    chip = image.crop(crop)
    if turns:
        chip = Image.fromarray(np.rot90(np.asarray(chip), turns))
    features = engine.encode_image(chip)
    encode_s = time.perf_counter() - started
    packed, scores = {}, {}
    for kind in kinds:
        proposals = engine.proposals(features, PROMPTS[kind], chip.size, **OPTIONS)
        native = [(native_mask(p.mask, turns, crop, image.size), p.score) for p in proposals if np.any(p.mask)]
        masks = np.stack([mask for mask, _ in native]) if native else np.zeros((0, image.height, image.width), bool)
        packed[kind] = np.packbits(masks, axis=-1)
        scores[kind] = [float(confidence) for _, confidence in native]
    record = {'case_id': directory.name, 'size': list(image.size), 'crop': list(crop), 'quarter_turns': turns,
              'scores': scores, 'detector_seconds': time.perf_counter() - started}
    if name == 'whole':
        record['map_buildings'], record['map_seconds'] = tile_baselines(image, frame, cfg, dino, engine, features, encode_s)
    path = directory / f'{name}.npz'
    with tempfile.NamedTemporaryFile(dir=directory, suffix='.npz', delete=False) as dest:
        temp = Path(dest.name)
    try:
        np.savez_compressed(temp, **packed)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    record['masks_sha256'] = digest(path)
    atomic_json(record_path, record)
    print(f'{directory.name} {name} { {k:len(v) for k,v in scores.items()} }', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', action='append', required=True, help='Address ID / scene ID, e.g. 29790/house-30286')
    parser.add_argument('--objects-for', type=int, action='append', default=[])
    parser.add_argument('--width-m', type=float, default=56.)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if any(not re.fullmatch(r'\d+/[A-Za-z0-9_-]{1,100}', item) for item in args.case):
        parser.error('Expected an address ID followed by / and a scene ID')
    models = Path('scripts/ml/models/sam3')
    cfg = PipelineConfig(seg_model=Path('scripts/ml/models/dinov3s_buildings.onnx'), require_models=True, use_osm=False)
    provider = 'CPUExecutionProvider'
    ml = Path(__file__).resolve().parents[1]
    code = [Path(__file__), Path(__file__).with_name('local_refinement.py'),
            *(ml / (s + '.py') for s in ('sam3', 'pipeline', 'imagery', 'footprints', 'segmentation', 'roof', 'presets'))]
    models_info = {'sam3': model_fingerprint(models), 'dino': digest(cfg.seg_model)}
    engine = dino = None
    args.out.mkdir(parents=True, exist_ok=True)
    with Path('data/scenes/.extraction.lock').open('r') as lock, sqlite3.connect(
            'file:data/australia_geo.db?mode=ro&immutable=1', uri=True) as db:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(75, 'Another extraction is active. Retry after it finishes.\n')
        cases = {}
        for case in dict.fromkeys(args.case):
            number, scene_id = case.split('/')
            addr = db.execute('select full_address,lat,lon from addresses where id=?', (int(number),)).fetchone()
            if addr is None:
                raise ValueError(f'Unknown address ID {number}')
            folder = Path('data/scenes') / scene_id
            scene = json.loads((folder / 'latest.json').read_text())
            scene = {k: scene[k] for k in ('id', 'image_sha256', 'image_width', 'image_height', 'centroid',
                                           'pixel_to_meters', 'meters_to_pixel')}
            raw = (folder / (scene['image_sha256'] + '.png')).read_bytes()
            if scene['id'] != scene_id or hashlib.sha256(raw).hexdigest() != scene['image_sha256']:
                raise ValueError('Registered scene or source pixels changed')
            with Image.open(io.BytesIO(raw)) as source:
                image = source.convert('RGB')
            if image.size != (scene['image_width'], scene['image_height']):
                raise ValueError('Source dimensions differ from the scene frame')
            pin = wgs84_to_pixels([[addr[2], addr[1]]], scene)[0]
            frame = np.array(scene['pixel_to_meters'])
            crop = address_window(image.size, pin, frame, args.width_m)
            kinds = ['building', 'solar_panel', 'tree'] if int(number) in args.objects_for else ['building']
            config = {'address_id': int(number), 'address': addr[0], 'address_lonlat': [addr[2], addr[1]],
                      'pin_xy': pin, 'scene': scene, 'width_m': args.width_m, 'crop': list(crop),
                      'kinds': kinds, 'prompts': {k: PROMPTS[k] for k in kinds}, **OPTIONS,
                      'models': models_info, 'provider': provider, 'code': {p.name: digest(p) for p in code}}
            case_id = signature(config)[:16]
            directory = args.out / case_id
            directory.mkdir(exist_ok=True)
            atomic_json(directory / 'config.json', config)
            views = [('whole', (0, 0, *image.size), 0), *((f'crop{turn * 90}', crop, turn) for turn in range(4))]
            for name, rect, turns in views:
                if not (directory / (name + '.json')).exists() and engine is None:
                    engine = Sam3TextSegmenter(models, providers=[provider])
                    dino = build_segmenter(cfg, providers=[provider])
                capture_view(directory, name, image, rect, turns, kinds if name == 'whole' else ['building'],
                             engine, frame, dino, cfg)
            cases[case] = case_id
            atomic_json(args.out / 'cases.json', cases)


if __name__ == '__main__':
    main()
