"""Dated views of a few saved scenes. The later and earlier photographs are drawn like the saved one, with other light."""
import copy
import hashlib
import json
import shutil
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, '.')
from PIL import Image, ImageDraw

from scripts.ml.scene_batch import signature
from scripts.ml.scene_training import atomic_json
from scripts.ml.temporal_evidence import reflect_objects, stable_composite
from scripts.mock.lib.workbench import (
    ROOT,
    Frame,
    aerial,
    days_ago,
    features,
    iso,
    latest,
    metres,
    objects,
    png,
    sha,
    short,
)

BASE = ROOT/'data/roof-review-loop/multidate'
CREDIT = 'Mock source, made up'
day = lambda days: iso(days)[:10]
# How each flight looks: age in days, light, dryness of the grass, and what stands there or doesn't yet.
FLIGHTS = [(70, {'light': 1.04, 'dry': .15}), (440, {'light': .9, 'dry': .75}), (1160, {'light': .97, 'dry': .4})]


def frame_of(model):
    mpp = model['pixel_to_meters'][0][0]
    return Frame(*metres(model['centroid']['lon'], model['centroid']['lat']), model['image_width'], mpp)


def flight(model, number):
    """One dated photograph, and the outlines found in it. A tree was smaller and a shed not built in the older ones."""
    frame = frame_of(model)
    items, (_, look) = features(*frame.box), FLIGHTS[number]
    gone = [i['key'] for i in items if (i.get('structure_kind') == 'shed' and number == 2) or (i['kind'] == 'car' and (len(i['key'])+number) % 2)]
    image = aerial(frame, items, hide=gone, **look)
    found, _ = objects(f'{model["id"]} {day(FLIGHTS[number][0])}', frame, [i for i in items if i['key'] not in gone], kinds={'building', 'tree', 'solar_panel'}, jitter=number*1.4)
    for obj in found:
        obj.pop('address_id', None)
    return image, found


def write(folder, name, image):
    data = png(image)
    (folder/name).write_bytes(data)
    return sha(data)


def begin(name, scene_id, **more):
    run = short('imagery '+name)
    folder = BASE/'runs'/run
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    raw = (ROOT/'data/scenes'/scene_id/'latest.json').read_bytes()
    model = json.loads(raw)
    (folder/'input.json').write_bytes(raw)
    shutil.copyfile(ROOT/'data/scenes'/scene_id/f'{model["image_sha256"]}.png', folder/'saved-source.png')
    return folder, model, {'run': run, 'scene_id': scene_id, 'title': model['title'], 'source_sha256': hashlib.sha256(raw).hexdigest(), 'source_image_sha256': model['image_sha256'], 'code_sha256': sha('mock'),
                           'status': 'running', 'stage': '', 'updated_at': days_ago(1), 'captures': [], 'rows': [], 'reference_date': None, 'published': False,
                           'image_width': model['image_width'], 'image_height': model['image_height'], **more}


def record(i, status, reason, **more):
    return {'index': i, 'acquisition_date': day(FLIGHTS[i][0]), 'release_title': f'Mock archive, release {i+1}', 'acquisition_id': f'mock-{i}', 'provider': CREDIT, 'source': 'mock', 'resolution_m': (.15, .3, .5)[i], 'accuracy_m': 1.2,
            'status': status, 'reason': reason, **more}


def finished(name, scene_id, stale=False):
    folder, model, report = begin(name, scene_id)
    accepted, records = [], []
    for i in range(3):
        image, found = flight(model, i)
        write(folder, f'capture-{i}.png', image)
        if i == 2:  # The oldest one doesn't line up, so it is shown on its own.
            records.append(record(i, 'rejected', 'Alignment lacks distributed support or exceeds movement limits', registration={'status': 'rejected', 'reason': 'Alignment lacks distributed support or exceeds movement limits', 'matches': 41}))
            continue
        valid = np.ones((image.height, image.width), bool)
        if i:
            valid[:, :image.width//6] = False  # The second flight missed the western edge.
        registration = {'status': 'accepted', 'reason': 'Newest available dated reference' if not i else 'Registered to the reference photograph', 'transform': [[1, 0, 0], [0, 1, 0]], 'check_median_residual_px': round(.2+i*.4, 2)}
        records.append(record(i, 'accepted', '', registration=registration, counts=dict(Counter(o['kind'] for o in found)), pixel_sha256=sha(image.tobytes())))
        write(folder, f'aligned-{i}.png', image)
        write(folder, f'valid-{i}.png', Image.fromarray(valid.astype(np.uint8)*255))
        atomic_json(folder/f'objects-{i}.json', {'objects': found, 'scans': {}})
        accepted.append({**records[-1], 'image': image, 'valid': valid, 'objects': found})
    reference = {**copy.deepcopy(model), 'objects': accepted[0]['objects'], 'groups': [], 'image_sha256': write(folder, 'reference.png', accepted[0]['image'])}
    reference.pop('model_signature')
    reference['model_signature'] = signature(reference)
    atomic_json(folder/'reference.json', reference)
    fused, used, fusion = stable_composite(accepted[0]['image'], [accepted[1]['image']], [accepted[1]['valid']])
    write(folder, 'combined.png', fused)
    write(folder, 'combined-mask.png', Image.fromarray(used.astype(np.uint8)*255))
    rows, proposals = reflect_objects(reference['objects'], accepted, accepted[0]['image'].size, model['pixel_to_meters'][0][0])
    shapes = {o['id']: o for o in reference['objects']}
    fitted = []
    for proposal in proposals[:6]:
        source = shapes[proposal['id']]
        fitted.append({**source, 'label': proposal.get('label', source['label']), 'source': proposal['source'], 'status': 'candidate', 'geometry_reviewed': False})
    ready = {o['id'] for o in fitted if o.get('roof_annotation')}
    for row in rows:
        row['surface_fitted'] = row['object_id'] in ready
    candidate = {**copy.deepcopy(reference), 'objects': fitted, 'scans': {}, 'image_sha256': sha((folder/'combined.png').read_bytes())}
    candidate.pop('model_signature')
    candidate['model_signature'] = signature(candidate)
    atomic_json(folder/'candidate.json', candidate)
    report.update(status='complete', stage='Comparison ready', captures=records, rows=rows, fusion=fusion, reference_date=records[0]['acquisition_date'],
                  summary={'objects_compared': len(rows), 'consistent': sum(r['status'] == 'consistent' for r in rows), 'needs_review': sum(r['status'] == 'needs_review' for r in rows),
                           'roof_boundary_candidates': len(proposals), 'roof_surfaces_fitted': len(ready), 'roof_surfaces_queued': max(0, len(proposals)-6)},
                  note='Mock comparison. Every photograph in it was drawn.')
    if stale:
        report['source_sha256'] = sha('an earlier model')
    atomic_json(folder/'report.json', report)


def unfinished():
    """The four ways a comparison can be short of a result."""
    folder, model, report = begin('running', 'house-30286', stage='Estimating roofs, trees and solar arrays: '+day(440)+' (2/2)', reference_date=day(70))
    image, found = flight(model, 0)
    for name in ('capture-0.png', 'aligned-0.png', 'reference.png'):
        write(folder, name, image)
    atomic_json(folder/'objects-0.json', {'objects': found, 'scans': {}})
    atomic_json(folder/'reference.json', {**model, 'objects': found, 'groups': []})
    # No worker stands behind it. The time is years ahead, so the page keeps showing it at work.
    atomic_json(folder/'report.json', {**report, 'updated_at': days_ago(-3650), 'captures': [record(0, 'accepted', '', registration={'status': 'accepted', 'reason': 'Newest available dated reference'})]})
    folder, _, report = begin('interrupted', 'house-25822', stage='Loading detector for independent date estimates')
    atomic_json(folder/'report.json', {**report, 'updated_at': days_ago(3)})
    folder, _, report = begin('failed', 'house-25833', status='failed', stage='Mock archive answered with an empty list of dates. Nothing was changed, and the saved photograph and its outlines are as they were before this comparison began.')
    atomic_json(folder/'report.json', report)
    folder, _, report = begin('nothing to compare', 'house-31044', status='needs_evidence', stage='No alternate image passed registration; original retained')
    atomic_json(folder/'report.json', {**report, 'captures': [record(0, 'failed', 'The mock archive has no picture of this corner.'), record(1, 'failed', 'The mock archive has no picture of this corner.')]})


def stack(name, scene_id, count, status):
    """Views registered onto the saved photograph's own grid."""
    model = latest(scene_id)
    folder = BASE/'stacks'/short('stack '+name)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    captures, assets, images = [], {}, [Image.open(ROOT/'data/scenes'/scene_id/f'{model["image_sha256"]}.png').convert('RGB')]

    def keep(name, image):
        assets[name] = {'path': name, 'sha256': write(folder, name, image)}
    for i in range(3):
        fits = i < count
        captures.append({'index': i, 'date': day(FLIGHTS[i][0]), 'sensor': f'Mock camera {i+1}', 'status': 'accepted' if fits else 'rejected', 'attribution': CREDIT, 'resolution_m': (.15, .3, .5)[i],
                         'registration': {'accepted': fits, 'method': 'mock-registration', 'coverage': round(.97-i*.12, 2) if fits else .08, 'reason': None if fits else 'Too few windows agree'}})
        if not fits:
            continue
        image, _ = flight(model, i)
        images.append(image)
        valid = Image.new('L', image.size, 255)
        if i:
            ImageDraw.Draw(valid).rectangle([0, 0, image.width*i//10, image.height], fill=0)
        keep(f'aligned-{i}.png', image)
        keep(f'valid-{i}.png', valid)
    if count:
        together = np.median(np.stack([np.asarray(i) for i in images]), axis=0) if count > 1 else np.mean(np.stack([np.asarray(i) for i in images]), axis=0)
        keep('enhanced-median-rgb.png' if count > 1 else 'enhanced-pair-rgb.png', Image.fromarray(together.astype(np.uint8)))
    atomic_json(folder/'report.json', {'version': 'mock', 'computed_at': iso(3, 6), 'stack_id': folder.name, 'status': status, 'reason': None if count else 'Fewer than two dates could be registered', 'scene_id': scene_id, 'source_image_sha256': model['image_sha256'],
                                       'image_width': model['image_width'], 'image_height': model['image_height'], 'method': 'mock-registration', 'n_accepted': count, 'captures': captures, 'assets': assets,
                                       'stack': {'mode': 'stack' if count > 1 else 'pair'} if count else None})


def main():
    finished('finished', 'house-29790')
    finished('finished, then changed', 'house-30296', stale=True)
    unfinished()
    stack('three dates', 'house-29790', 3, 'available')
    stack('two views', 'house-30286', 1, 'pair')
    stack('nothing fits', 'house-31007', 0, 'not_available')


if __name__ == '__main__':
    main()
