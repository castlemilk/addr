"""Exports, roof classifiers and proposal filters, made by addr's own code from the mock reviews."""
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, '.')
from scripts.ml import (
    scene_candidate_validation,
    train_scene_proposals,
    train_scene_roofs,
)
from scripts.ml.scene_evaluation import evaluate_objects
from scripts.ml.scene_experiment import frozen_layers
from scripts.ml.scene_training import atomic_json, export_scenes
from scripts.mock.lib.workbench import ROOT, days_ago, dice, measure, sha, short

OUT = ROOT/'data/training'
MODELS = {'mock-detector': sha('mock detector')}
#: The one validation photograph kept out of the first export, so that a later check has something new to look at.
LATER = 'roof_training_250-30381'
# How each wording behaves: extra outlines per picture, how different they look, and whether some true ones look like extras.
STYLES = {'solar panel': {'extra': 4, 'plain': True}, 'rooftop solar array': {'extra': 5, 'plain': True, 'odd': .5}, 'photovoltaic module': {'extra': 1, 'plain': False},
          'building roof': {'extra': 6, 'plain': True}}


def earlier():
    """An export from before the last photograph was reviewed. It has to be read from the same relative paths."""
    old = ROOT/'data/mock/earlier'
    shutil.rmtree(old, ignore_errors=True)
    (old/'data/scenes').mkdir(parents=True)
    for folder in (ROOT/'data/scenes').iterdir():
        if folder.is_dir() and folder.name != LATER and not folder.name.startswith('mooroolbark'):
            (old/'data/scenes'/folder.name).symlink_to(folder)
    (old/'data/cohorts').symlink_to(ROOT/'data/cohorts')
    os.chdir(old)
    try:
        version = export_scenes()['version']
    finally:
        os.chdir(ROOT)
    shutil.move(old/'data/training/scenes'/version, OUT/'scenes'/version)
    shutil.rmtree(old)
    return OUT/'scenes'/version


def outlines(row, kind, prompt):
    """What the detector would report: most checked outlines, a little off, and some that are something else."""
    style, roll = STYLES[prompt], dice(f'{row["scene_id"]} {prompt}')
    size, affine = row['image_width'], np.array(row['pixel_to_meters'])
    colour = {o['id']: o['model']['color'] for o in row['prediction']}
    found = []

    def add(ring, score, colour, like):
        item = {'kind': kind, 'colour': colour}
        found.append({'id': short(f'{row["scene_id"]} {prompt} {len(found)}'), 'kind': kind, 'label': f'{prompt.capitalize()} proposal {len(found)+1}', 'ring': ring, 'status': 'candidate', 'geometry_reviewed': False,
                      'source': 'sam3-text-onnx', 'score': round(score, 4), 'prompt': prompt, 'model': {**measure(ring, affine, item), **({'placement': 'roof', 'solar': {'tilt_deg': 22, 'azimuth_deg': 0, 'clearance_m': .1}} if like else {})}})
    truth = [o for o in row['reference'] if o['kind'] == kind]
    for obj in truth:
        odd = roll.random() < style.get('odd', 0)
        if roll.random() < .06 and len(truth) > 3:
            continue
        ring = [[min(size, max(0, x+roll.uniform(-.7, .7))), min(size, max(0, y+roll.uniform(-.7, .7)))] for x, y in obj['ring']]
        add(ring, roll.uniform(.46, .55) if odd else roll.uniform(.78, .96), '#8a8e7a' if odd else colour.get(obj['id'], '#26344f'), kind == 'solar_panel')
    for _ in range(style['extra']):
        w, h = roll.uniform(14, 60), roll.uniform(14, 60)
        x, y = roll.uniform(2, size-w-2), roll.uniform(2, size-h-2)
        add([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], roll.uniform(.46, .6) if style['plain'] else roll.uniform(.8, .95), roll.choice(('#8a8e7a', '#9aa07c', '#77777a')) if style['plain'] else '#2b3850', kind == 'solar_panel')
    return found


def looked(layer, row, kind, prompts, _segmenter=None, _root=None):
    references = [o for o in row['reference'] if o['kind'] == kind]
    result = {key: layer[key] for key in ('scene_id', 'split', 'spatial_group', 'revision', 'image_sha256', 'model_signature')}
    result.update(baseline=evaluate_objects([o for o in row['prediction'] if o['kind'] == kind], references), prompts={})
    for prompt in prompts:
        found = outlines(row, kind, prompt)
        result['prompts'][prompt] = {'metrics': evaluate_objects(found, references), 'predictions': found}
    return result


def experiment(dataset, kind, prompts):
    version, layers = frozen_layers(dataset, kind)
    config = {'schema_version': 1, 'dataset_version': version, 'kind': kind, 'prompts': prompts, 'splits': ['train', 'validation'], 'threshold': .45, 'max_proposals': 80, 'models': MODELS, 'code': {'mock': sha('mock')}}
    run = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    folder = ROOT/'data/experiments/scenes'/run
    folder.mkdir(parents=True)
    atomic_json(folder/'config.json', config)
    for layer, row in layers:
        atomic_json(folder/f'{row["scene_id"]}.json', {'run_id': run, 'result': looked(layer, row, kind, prompts)})
    return folder


def main_of(module, *words):
    """Runs one of addr's own commands in this process and gives back what it printed last."""
    kept, sys.argv, said = sys.argv, [module.__name__, *map(str, words)], io.StringIO()
    try:
        with contextlib.redirect_stdout(said):
            module.main()
    finally:
        sys.argv = kept
    return said.getvalue()


def aged(folder, days):
    for file in folder.rglob('*'):
        os.utime(file, (days_ago(days), days_ago(days)))


def candidate(dataset, folder, prompt, days, *more):
    said = json.loads(main_of(train_scene_proposals, '--dataset', dataset, '--experiment', folder, '--prompt', prompt, *more))
    aged(OUT/'scene-proposals'/said['candidate_id'], days)
    return said


def roofs(dataset, days, needs=None, support=None):
    """One run of the roof classifier. Other demands than addr's own bring out the other ways it can end."""
    asked, seen = train_scene_roofs.REQUIREMENTS, train_scene_roofs.MIN_SUPPORT
    train_scene_roofs.REQUIREMENTS, train_scene_roofs.MIN_SUPPORT = needs or asked, support or seen
    try:
        report = train_scene_roofs.run(dataset, out=OUT/'scene-roofs', root=ROOT)
    finally:
        train_scene_roofs.REQUIREMENTS, train_scene_roofs.MIN_SUPPORT = asked, seen
    folder = OUT/'scene-roofs'/report['run_id']
    aged(folder, days)
    return folder, report


def main():
    for part in ('scenes', 'scene-roofs', 'scene-proposals'):
        shutil.rmtree(OUT/part, ignore_errors=True)
    shutil.rmtree(ROOT/'data/experiments/scenes', ignore_errors=True)
    (OUT/'scenes').mkdir(parents=True)
    first = earlier()
    now = OUT/'scenes'/export_scenes()['version']
    few = lambda train, check, last: {'train': {'roofs_per_class': train, 'areas_per_class': 2}, 'validation': {'roofs_per_class': check, 'areas_per_class': 1}, 'test': {'roofs_per_class': last, 'areas_per_class': 1}}
    runs = [roofs(first, 21, {k: {'roofs_per_class': 40, 'areas_per_class': 6} for k in ('train', 'validation', 'test')}), roofs(first, 12, few(3, 1, 8), .68), roofs(now, 2, few(3, 1, 2))]
    print([(r['status'], r['test_evaluation'], r.get('promotion_eligible')) for _, r in runs])
    # A run somebody edited by hand after it was published. The page has to say it can't be trusted.
    broken = OUT/'scene-roofs'/short('edited run')
    shutil.copytree(runs[0][0], broken)
    (broken/'training-report.json').write_text('{}')

    solar = experiment(first, 'solar_panel', list(STYLES)[:3])
    made = [candidate(first, solar, prompt, 11-i*2) for i, prompt in enumerate(list(STYLES)[:3])]
    made.append(candidate(first, experiment(first, 'building', ['building roof']), 'building roof', 4, '--supplemental', now))
    for report in made:
        print(report['provenance']['prompt'], *[{k: report[side]['splits']['validation'][k] for k in ('matched', 'extra', 'missed')} for side in ('baseline', 'metrics')] if 'metrics' in report else '')
    # One of them is tried again on the photograph that was reviewed later.
    check = scene_candidate_validation
    check.model_fingerprint, check.Sam3TextSegmenter, check.evaluate_image = lambda _: MODELS, lambda _: None, looked
    for report in made[:2]:
        main_of(check, '--candidate', report['candidate_id'], '--dataset', now)
        aged(OUT/'scene-proposals'/report['candidate_id']/'checks', 1)
    lost = OUT/'scene-proposals'/short('half a candidate')
    lost.mkdir()
    (lost/'model.json').write_text('{}')
    (lost/'report.json').write_text('{}')


if __name__ == '__main__':
    main()
