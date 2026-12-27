"""The roof self-review batch. addr's own helpers group the lots and build the flat alternative. The outcomes are made up."""
import copy
import hashlib
import json
import shutil
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, '.')
from PIL import Image

from scripts.ml.roof_block_context import lot_context, rings
from scripts.ml.roof_family_review import flat_alternative
from scripts.ml.scene_training import atomic_json
from scripts.mock.lib.workbench import (
    ROOT,
    RUN,
    days_ago,
    dice,
    iso,
    metres,
    sha,
    short,
)

BASE = ROOT/'data/roof-review-loop'
tile = lambda x, y: f'mooroolbark-{RUN[:8]}-17-{x}-{y}'
PARCELS = json.loads(next((ROOT/'data/scene-parcels').glob('*.json')).read_text())['data']


def raw(scene_id):
    data = (ROOT/'data/scenes'/scene_id/'latest.json').read_bytes()
    return data, json.loads(data)


def houses(scene):
    edge = box(3, 3, scene['image_width']-3, scene['image_height']-3)
    return [o for o in scene['objects'] if o['kind'] == 'building' and o.get('roof_annotation') and o['roof_type'] != 'flat' and o['model']['area_m2'] > 90 and edge.contains(Polygon(o['ring']))]


def audit(roll, good):
    return {'geometry_passed': good or roll.random() < .5, 'fixed_observations': roll.randint(60, 240), 'boundary_edge_distance_px': round(roll.uniform(.5, 1.4) if good else roll.uniform(2, 5), 2),
            'cost': {'crease_runs': roll.randint(3, 6) if good else roll.randint(7, 14), 'image_line_mismatch_m': round(roll.uniform(.1, .5) if good else roll.uniform(.8, 2.4), 2), 'supported_fold_fraction': round(roll.uniform(.7, .95) if good else roll.uniform(.1, .45), 2)}}


def other_shape(obj, scene):
    """Another idea of the same roof: the same outline, with its ridge moved across."""
    made = copy.deepcopy(obj)
    graph, affine = made['roof_annotation'], np.array(scene['meters_to_pixel'])
    ridge = {i for e in graph['edges'] if e['kind'] == 'ridge' for i in (e['a'], e['b'])}
    centre = np.mean([v[:2] for v in graph['vertices']], axis=0)
    for i in ridge:
        v = graph['vertices'][i]
        inside = [centre[0]+(v[0]-centre[0])*.8, centre[1]+(v[1]-centre[1])*.8]
        if Polygon(obj['ring']).buffer(-2).contains(Polygon([(p[0], p[1]) for p in (np.c_[[inside, [inside[0]+.05, inside[1]], [inside[0], inside[1]+.05]], np.ones(3)] @ affine)])):
            v[0], v[1] = round(float(inside[0]), 9), round(float(inside[1]), 9)
    made['roof_parts'] = [{'ring_meters': [graph['vertices'][i][:2] for i in face], 'ring_z': [graph['vertices'][i][2] for i in face]} for face in graph['faces']]
    made['roof_lines'] = [{'line_meters': [graph['vertices'][e['a']][:2], graph['vertices'][e['b']][:2]], 'kind': e['kind']} for e in graph['edges']]
    made['roof_geometry_source'] = 'self-review-candidate'
    return made


def lots(block, scene, obj, unfinished=False):
    """What a search inside each lot found: its share of the roof, and where one share ends and the next begins."""
    scale = abs(np.linalg.det(np.array(scene['pixel_to_meters'])[:2]))
    found, roofs = [], unary_union([Polygon(o['ring']) for o in scene['objects'] if o['id'] in {m['object_id'] for m in block['members']} or o['id'] == obj['id']])
    numbered = [lot for lot in block['lots'] if str(lot['lot']).isdigit()]
    for i, lot in enumerate(numbered):
        land = unary_union([Polygon(p[0], p[1:]) for p in lot['polygons']])
        share = roofs.intersection(land)
        status = ('not_run' if unfinished else 'needs_review') if not share.is_empty else 'no_roof_evidence'
        if not unfinished and i % 5 == 3:
            status = 'needs_context'
        if not unfinished and i % 7 == 5:
            status = 'failed'
        shown = status == 'needs_review'
        cut = share.boundary.intersection(land.boundary) if shown else None
        lines = [[list(p) for p in g.coords] for g in (getattr(cut, 'geoms', [cut]) if cut is not None else []) if g.geom_type == 'LineString' and g.length > 2]
        edge = share.boundary.difference(land.boundary.buffer(.5)) if shown else None
        found.append({'pfi': lot['pfi'], 'lot': lot['lot'], 'status': status, 'parcel_polygons': lot['polygons'], 'polygons': rings(share) if shown else [], 'parent_object_ids': [obj['id']], 'horizontal_uncertainty_m': None if i == 1 else lot['horizontal_uncertainty_m'],
                      'reason': {'needs_review': 'A share of the joined roof lies in this lot.', 'not_run': 'This lot is ready to be searched.', 'no_roof_evidence': 'Nothing that looks like a roof was found here.', 'needs_context': 'The roof runs past the edge of the search. A wider crop is needed.',
                                 'failed': 'The search stopped before it finished.'}[status],
                      **({'roof_edges': [[list(p) for p in g.coords] for g in getattr(edge, 'geoms', [edge]) if g.length > 2], 'allocation_edges': lines, 'uncertain_polygons': rings(share.buffer(4).difference(land)), 'area_m2': round(share.area*scale, 1), 'lot_coverage_fraction': round(share.area/land.area, 2),
                          'boundary_fits': [{'accepted': i % 2 == 0}], 'crop_polygons': rings(affinity.scale(share, .93, .97))} if shown else {}),
                      **({'boundary_strategy': 'context-retained', 'context_boundary_fits': [{'accepted': True}], 'scale_comparison': {'lost_context_fraction': .18}} if shown and i == 2 else {})})
    if unfinished:
        return {'status': 'not_run', 'reason': 'Search areas are prepared for every numbered lot.', 'lots': found}
    return {'status': 'partial' if any(lot['status'] in ('failed', 'needs_context') for lot in found) else 'complete', 'reason': 'Each numbered lot was searched on its own.', 'lots': found}


STEPS = {'shape': ('Compare another roof shape', 'The folds disagree with the lines in the photograph.', 'Try a shape with fewer faces.'),
         'edge': ('Correct the outline first', 'Two corners stand well outside the gutter.', 'Move them, then look at the ridge.'),
         'capture_context': ('Find a fuller photograph', 'The roof is cut off by the edge of this picture.', 'Open a picture that shows all of it.'),
         'imagery': ('Wait for a clearer photograph', 'Shade covers half of the roof.', 'Look again when another date is in.')}


def advice(*codes):
    return {'primary': codes[0], 'actions': [dict(zip(('code', 'title', 'reason', 'action'), (code, *STEPS[code]))) for code in codes]}


def main():
    run = short('self-review batch')
    folder = BASE/'runs'/run
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    rows, notes = [], []

    def add(scene_id, obj, status, reason, *, candidate=None, band=None, note=None, sha256=None, model=None, **more):
        data, scene = raw(scene_id)
        i = len(rows)
        (folder/f'input-{i}.json').write_bytes(data)
        row = {'scene_id': scene_id, 'object_id': obj['id'], 'input_key': sha(scene_id+obj['id']), 'source_model': model or scene['model_signature'], 'input_sha256': sha256 or hashlib.sha256(data).hexdigest(), 'image_sha256': scene['image_sha256'],
               'label': obj['label'], 'capture_title': scene['title'], 'review_url': f'/scenes?scene={scene_id}&object={obj["id"]}&kind=building&status=all&layer=model', 'source_band': 'low', 'status': status, 'reason': reason, **more}
        if band:
            row['candidate_band'] = band
        rows.append(row)
        if status in ('candidate_ready', 'no_safe_gain', 'needs_evidence'):
            row['imagery_review'] = {'ground_pixel_m': round(scene['pixel_to_meters'][0][0], 3), 'acquisition_date': None if i % 2 else iso(400)[:10], 'provider': 'Mock source, made up', 'enhancement': 'contrast only', 'reason': 'Drawn at this size. A closer look adds nothing.'}
        atomic_json(folder/f'object-{i}.json', {'result': {'status': status, 'reason': reason}, 'candidate': candidate})
        if note:
            notes.append({**{k: row[k] for k in ('scene_id', 'object_id', 'source_model', 'input_sha256')}, **note})
        return row

    def pick(scene_id, n=0):
        _, scene = raw(scene_id)
        return scene, houses(scene)[n]
    roll = dice('self-review')
    before, after = (lambda: audit(roll, False)), (lambda: audit(roll, True))
    said = lambda title, seen, ask, next_step, category: {'title': title, 'observed': seen, 'question': ask, 'next_experiment': next_step, 'category': category}

    # A better shape that is ready to look at.
    scene, obj = pick(tile(118443, 80415), 2)
    add(scene['id'], obj, 'candidate_ready', 'Fewer folds, and more of them follow a line in the photograph.', candidate=other_shape(obj, scene), band='medium', strategy='simpler-hip', before=before(), after=after(), triage=advice('shape'),
        attempts=[{'strategy': 'simpler-hip', 'eligible': True, 'reason': 'Passed every check.'}, {'strategy': 'split-ridge', 'eligible': False, 'reason': 'Added a fold that nothing in the photograph supports.'}, {'strategy': 'flat', 'eligible': False, 'reason': 'A level roof needs a reviewer to say so.'}],
        note=said('The ridge may sit too far east', 'The light falls on both long sides in the same way.', 'Is the ridge in the middle of the roof?', 'Fit the ridge to the lightest line.', 'shape'))
    # The building of twelve homes: one roof, many lots.
    scene = raw(tile(118442, 80418))[1]
    cx, cy = -108+3*18+9, (1-4)*92+18  # The lot with the units, in the district's own metres.
    lon, lat = metres(scene['centroid']['lon'], scene['centroid']['lat'])
    to_pixel = np.array(scene['meters_to_pixel'])
    spot = np.array([cx-lon, cy-lat, 1]) @ to_pixel
    obj = min((o for o in scene['objects'] if o['kind'] == 'building' and o.get('roof_annotation')), key=lambda o: Polygon(o['ring']).centroid.distance(Polygon([spot, spot+[1, 0], spot+[0, 1]])))
    photo = Image.open(ROOT/'data/scenes'/scene['id']/f'{scene["image_sha256"]}.png').convert('RGB')
    block = lot_context(scene, obj, PARCELS)
    family = flat_alternative(obj, scene, photo)
    for member in block['members']:
        roof = next(o for o in scene['objects'] if o['id'] == member['object_id'])
        other = family if roof['id'] == obj['id'] else flat_alternative(roof, scene, photo)
        member.update(flat_hypothesis=next((a['object'] for a in other['alternatives'] if a['geometry_passed']), None), boundary_review=other.get('boundary_review'))
    west, south, east, north = Polygon(obj['ring']).bounds
    cuts = [[[west+(east-west)*i/12, south], [west+(east-west)*i/12, north]] for i in range(1, 12)]
    add(scene['id'], obj, 'needs_evidence', 'Several homes share this roof. Their walls can\'t be seen from above.', before=before(), family_review=family, triage=advice('edge', 'imagery'),
        property_review={**block, 'lot_review': lots(block, scene, obj)},
        unit_review={'status': 'estimated', 'reason': 'Vents repeat along the roof at even steps.', 'estimated_sections': 12, 'boundary_uncertainty_m': 1.4, 'detector': 'sam3-equipment-candidates', 'cuts_pixels': cuts, 'fixtures': [{'point': [(a[0][0]+7), (south+north)/2], 'kind': 'vent'} for a in cuts]},
        note=said('One roof over many homes', 'There is one long ridge and no step in the outline.', 'How many front doors face the street?', 'Search inside each lot on its own.', 'data'))
    # The same land question before anybody has searched the lots.
    scene, obj = pick(tile(118442, 80416), 4)
    photo = Image.open(ROOT/'data/scenes'/scene['id']/f'{scene["image_sha256"]}.png').convert('RGB')
    block = lot_context(scene, obj, PARCELS)
    row = add(scene['id'], obj, 'no_safe_gain', 'Every other shape scored worse than the one that is there.', before=before(), family_review=flat_alternative(obj, scene, photo), triage=advice('shape'), property_review={**block, 'lot_review': lots(block, scene, obj, True)},
              rejected_preview={'object': other_shape(obj, scene), 'audit': before(), 'strategy': 'moved-ridge', 'reason': 'The moved ridge crosses a line in the photograph.', 'eligible': False},
              attempts=[{'strategy': 'moved-ridge', 'eligible': False, 'reason': 'Lost support for two folds.'}], note=said('Panels may be read as folds', 'Dark bands run along the northern side.', 'Are these panels or a change of slope?', 'Mask the panels and fit the roof again.', 'solar'))
    row['property_review']['complete_in_image'] = False
    row['family_review']['boundary_review'] = {'accepted': True, 'output_vertices': 4, 'max_visible_deviation_m': .32, 'reason': 'Straight edges fit what can be seen.'}
    # Cut off by the edge of the picture.
    scene, obj = pick(tile(118441, 80408), 0)
    capture = advice('capture_context')
    near, twin = pick(tile(118442, 80408), 0)
    capture['fuller_captures'] = [{'scene_id': near['id'], 'object_id': twin['id'], 'capture_title': near['title'], 'review_url': f'/scenes?scene={near["id"]}&object={twin["id"]}&kind=building', 'target_coverage': .96, 'note': 'Overlap only.'}]
    add(scene['id'], obj, 'needs_evidence', 'The roof runs past the edge of the photograph.', before=before(), triage=capture, property_review={'status': 'unavailable', 'reason': 'No land records were found around this roof.', 'members': [], 'perimeter': [], 'lots': []},
        note=said('Half of the roof is missing', 'The outline ends in a straight line at the edge of the picture.', 'Does the other photograph show the same roof?', 'Fit the roof again on the fuller photograph.', 'imagery'))
    scene, obj = pick(tile(118443, 80406), 0)
    add(scene['id'], obj, 'skipped', 'Saved feedback or protected reference')
    scene, obj = pick(tile(118448, 80406), 0)
    add(scene['id'], obj, 'failed', 'The roof could not be fitted: the outline crosses itself near its third corner, and the repair that was tried moved the whole roof by more than a metre, which is more than this check allows.')
    # Roofs that somebody has answered since.
    folder_of = ROOT/'data/scenes'
    done = json.loads((folder_of/tile(118442, 80418)/'review.json').read_text())
    moved = next(o for o in done['objects'] if o['kind'] == 'building' and o['status'] == 'needs_adjustment')
    add(tile(118442, 80418), next(o for o in raw(tile(118442, 80418))[1]['objects'] if o['id'] == moved['id']), 'no_safe_gain', 'Every other shape scored worse than the one that is there.', before=before(), triage=advice('edge'))
    scene, obj = pick(tile(118443, 80416), 1)
    add(scene['id'], obj, 'no_safe_gain', 'Nothing better was found.', before=before(), triage=advice('shape'))
    scene, obj = pick(tile(118443, 80418), 3)
    add(scene['id'], obj, 'candidate_ready', 'The outline fits its gutters better.', candidate=other_shape(obj, scene), band='high', strategy='straight-outline', before=before(), after=after(), sha256=sha('an earlier scan'), triage=advice('edge'))

    atomic_json(folder/'reflections.json', {'schema_version': 1, 'rows': notes})
    atomic_json(folder/'report.json', {'run': run, 'fingerprint': sha('mock'), 'status': 'complete', 'created_at': days_ago(2), 'updated_at': days_ago(2, 1), 'total': len(rows), 'rows': rows,
                                       'selection_skips': {'Saved feedback or protected reference': 14, 'Held-out, mixed-split or invalid image frame': 61, 'Already checked with this model and reviewer': 3}, 'scope': 'Mock batch.'})
    atomic_json(BASE/'active.json', {'run': run})


if __name__ == '__main__':
    main()
