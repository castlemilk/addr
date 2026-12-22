"""Apply a frozen image-context filter to an existing SAM3 refinement comparison."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import mapping

from ..scene_batch import signature
from ..scene_candidate_validation import validation_layers
from ..scene_confidence import geographic
from ..scene_experiment import digest, frozen_layers
from ..scene_extract import polygon_details
from ..scene_proposal_features import image_context
from ..scene_training import atomic_json
from ..train_scene_proposals import checked_cases, model_feature_set, probabilities
from .local_refinement import score, summary


def filter_proposals(predictions, image, frame, model):
    objects = [{**p, 'model': polygon_details([tuple(point) for point in p['ring']], image, frame,
                                              p['kind'], p.get('holes'))} for p in predictions]
    values = probabilities(objects, model, image_context(objects, image))
    kept = [p for p, value in zip(predictions, values, strict=True) if value >= model['threshold']]
    return kept, {p['id']: float(value) for p, value in zip(predictions, values, strict=True)}


def run(pilot, dataset, candidate, root):
    config = json.loads((pilot / 'config.json').read_text())
    model_path = candidate / 'model.json'
    model = json.loads(model_path.read_text())
    run_id, candidate_id = signature(config)[:16], signature(model)[:16]
    if (run_id != pilot.name or candidate_id != candidate.name or model_feature_set(model) != 'image-context'
            or model['model_kind'] != 'regularized-logistic-proposal-quality'):
        raise ValueError('Expected a frozen refinement run and an identified image-context candidate')
    p = model['provenance']
    kind = p['kind']
    ml = Path(__file__).resolve().parents[1]
    if p['image_context_code'] != digest(ml / 'scene_proposal_features.py'):
        raise ValueError('Image feature implementation differs from the frozen candidate')
    if config['code']['scene_extract.py'] != digest(ml / 'scene_extract.py'):
        raise ValueError('Detector geometry implementation differs from the refinement run')
    original, original_id, used = checked_cases(root / 'data/training/scenes' / p['dataset_version'],
                                               root / 'data/experiments/scenes' / p['experiment_run'], p['prompt'])
    if (original_id != p['experiment_run'] or config['prompts'].get(kind) != p['prompt']
            or any(original[k] != config[k] for k in ('models', 'threshold', 'max_proposals'))):
        raise ValueError('Pilot and candidate detector settings differ')
    training = [case for case in used if case['split'] == 'train']
    if p.get('supplemental_dataset_version'):
        supplement = p['supplemental_dataset_version']
        if digest(root / 'data/training/scenes' / supplement / 'dataset.jsonl')[:16] != supplement:
            raise ValueError('Supplemental training dataset changed')
        training.extend({**case, 'split': 'train'} for case in json.loads((candidate / 'supplemental.json').read_text()))
    selected_images = {case['image_sha256'] for case in used if case['split'] == 'validation'}
    version, pairs = frozen_layers(dataset, kind)
    selected = validation_layers(pairs, training)
    cases = [case for case in config['cases'] if case['layer'] == f'{kind}/validation']
    if (version != config['dataset_version'] or not cases or
            {case['scene_id'] for case in cases} != {row['scene_id'] for _, row in selected}):
        raise ValueError('Expected the same reviewed validation images, disjoint from training')
    inventory = {case['scene_id']: case for case in cases}
    results, features = [], []
    for layer, row in selected:
        case = inventory[row['scene_id']]
        path = pilot / f'{kind}-{row["scene_id"]}.json'
        saved = json.loads(path.read_text())
        if (saved['run_id'] != run_id or any(saved.get(k) != v for k, v in case.items() if k != 'model_signature')
                or any(case[k] != layer[k] for k in ('split', 'spatial_group', 'revision', 'image_sha256', 'model_signature'))):
            raise ValueError('Pilot predictions differ from the reviewed validation layer')
        raw = (root / row['image_path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['image_sha256']:
            raise ValueError('Native image differs from the reviewed validation layer')
        with Image.open(io.BytesIO(raw)) as source:
            image = source.convert('RGB')
        frame = np.asarray(row['pixel_to_meters'])
        refs = [obj for obj in row['reference'] if obj['kind'] == kind]
        result = {**case, 'previous_use': 'model_selection' if row['image_sha256'] in selected_images else 'later_validation',
                  'input_sha256': digest(path), 'arms': {}, 'decisions': []}
        for arm in ('whole_image', 'local_with_fallback'):
            raw_predictions = saved['arms'][arm]['predictions']
            kept, values = filter_proposals(raw_predictions, image, frame, model)
            result['arms'][arm] = {'metrics': score(raw_predictions, refs, frame)}
            result['arms'][arm + '_filtered'] = {'metrics': score(kept, refs, frame), 'scores': values,
                                                'kept': [obj['id'] for obj in kept]}
            for obj in kept:
                features.append({'type': 'Feature', 'geometry': mapping(geographic(obj, row)),
                                 'properties': {'run_id': run_id, 'candidate_id': candidate_id, 'arm': arm,
                                                'scene_id': row['scene_id'], 'kind': kind, 'object_id': obj['id'],
                                                'quality_score': values[obj['id']], 'reviewed': False}})
        results.append(result)
    report = {'run_id': run_id, 'candidate_id': candidate_id, 'model_sha256': digest(model_path),
              'dataset_version': version, 'threshold': model['threshold'], 'scores': summary(results)['scores'],
              'by_previous_use': {group: summary([r for r in results if r['previous_use'] == group])['scores']
                                  for group in sorted({r['previous_use'] for r in results})},
              'images': results, 'scoring_code': digest(Path(__file__))}
    directory = pilot / candidate_id
    directory.mkdir(exist_ok=True)
    atomic_json(directory / 'map.geojson', {'type': 'FeatureCollection', 'features': features})
    atomic_json(directory / 'report.json', report)
    return directory


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--candidate', required=True, type=Path)
    args = parser.parse_args()
    print(run(args.run, args.dataset, args.candidate, Path('.')) / 'report.json')
