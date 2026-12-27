"""Review sets over the captured roofs: predictions, photographs, saved reviews and the training export made from them."""
import json
import math
import shutil
import sys
from collections import OrderedDict

from PIL import Image, ImageDraw

sys.path.insert(0, '.')
from shapely.geometry import Polygon

from scripts.ml.review_feedback import boundary_signature
from scripts.ml.roof_structure import audit_roof
from scripts.ml.train_roof_form import train
from scripts.ml.training_dataset import export_dataset, model_signature
from scripts.mock.lib.workbench import (
    HOMES,
    ROOT,
    Frame,
    aerial,
    dice,
    features,
    iso,
    metres,
    png,
)

RECORDS = OrderedDict((r['address_id'], r) for r in json.loads((ROOT/'public/address-roofs.json').read_text()))
HOME = {h['id']: h for h in HOMES}
OUT = ROOT/'data/reviews/cohorts'
SMALL, BIG = 'suburban_benchmark', 'roof_training_250'
LONG = 'Unit 1204, Building C, The Old Placeholder Woollen Mill and Dyeworks Apartments, 27-31 Mockingbird Parade, Mooroolbark VIC 3138'


def frame_of(record):
    return Frame(*metres(record['centroid']['lon'], record['centroid']['lat']), 512, .08)


def objects_on(address):
    """Panels, skylights and chimneys drawn on this roof, in metres from its middle."""
    record, home = RECORDS[address], HOME.get(address)
    if not home:
        return []
    frame, found = frame_of(record), []
    for item in features(*frame.box):
        if item.get('parent') != f"house {home['row']}/{home['side']}/{home['n']}":
            continue
        found.append({'id': f"{item['kind']}-{address}-{len(found)}", 'kind': item['kind'], 'ring_meters': [[round(v, 4) for v in frame.local(p)] for p in item['ring']],
                      'status': 'candidate', 'source': 'mock-detector', 'score': round(dice(f"{address} {item['key']}").uniform(.52, .97), 3)})
    return found


def prediction(address):
    record = RECORDS[address]
    model = record['rooflines']
    if not model:
        return None
    roll, ring = dice(f'report {address}'), record['ring_meters']
    frame = frame_of(record)
    pixels = [[p[0]/frame.mpp+frame.half, frame.half-p[1]/frame.mpp] for p in ring]
    to_pixels = lambda points: [[round(x/frame.mpp+frame.half, 2), round(frame.half-y/frame.mpp, 2)] for x, y in points]
    parts = [{'name': f'Face {i+1}', 'ring_meters': p['ring'], 'ring_z': p['z'], 'ring_pixels': to_pixels(p['ring']), 'area_m2': p['area_m2'],
              'area_3d_m2': round(p['area_m2']/math.cos(math.radians(p.get('pitch_deg') or 0)), 1), 'pitch_deg': p.get('pitch_deg'), 'slope_deg': p.get('slope_deg'),
              'pitch_ratio': f"{round(12*math.tan(math.radians(p.get('pitch_deg') or 0)), 1)}:12", 'azimuth_deg': p.get('azimuth_deg'), 'z_range': [min(p['z']), max(p['z'])], 'kind': p.get('kind', 'main_pitch')}
             for i, p in enumerate(model['parts'])]
    lines = [{**line, 'line_pixels': to_pixels(line['line_meters']), 'length_2d_m': round(math.dist(*line['line_meters']), 2), 'length_3d_m': round(math.dist(*line['line_meters']), 2), 'slope_deg': 0} for line in model['lines']]
    audit = audit_roof(parts, Polygon(ring), record['eave_height'], pitched=record['roof_type'] != 'flat')
    gabled = record['roof_type'] == 'gabled'
    # The two ends of the roof. A few are close calls, so the classifier has something to be unsure about.
    ends = []
    for i in range(0 if record['roof_type'] == 'flat' else 2):
        hip, gable = max(.02, roll.gauss(.22 if gabled else .68, .1)), max(.02, roll.gauss(.7 if gabled else .24, .1))
        ends.append({'edge_meters': [ring[i*2], ring[i*2+1]], 'hip_support': round(min(.98, hip), 4), 'gable_support': round(min(.98, gable), 4), 'image_choice': 'gable' if gable > hip else 'hip'})
    iou = round(min(.985, roll.gauss(.91, .04)), 3)
    warnings = [w for w, on in (('Trees cover part of the southern edge.', roll.random() < .2), ('Shadow line close to the eastern gutter.', roll.random() < .15)) if on]
    return {'address_id': address, 'pipeline_version': 'mock-v1', 'geometry_source': 'image-depth-estimate', 'height_source': 'relative-depth-estimate', 'footprint_coords': ring, 'ring_pixels': pixels,
            'footprint_area_m2': record['area_m2'], 'face_count': len(parts), 'roofline_count': len(lines), 'parts': parts, 'rooflines': lines, 'line_kinds': {'ridge': len(lines)}, 'part_kinds': {'main_pitch': len(parts)},
            'structure_audit': {k: audit[k] for k in ('passed', 'issues', 'max_planarity_error_m', 'max_seam_error_m') if k in audit}, 'image_structure_audit': {'passed': iou > .87, 'issues': [] if iou > .87 else ['weak-edge-support']},
            'roof_form_selection': {'source': 'image', 'gable_ends': sum(e['image_choice'] == 'gable' for e in ends), 'ambiguous_ends': sum(abs(e['hip_support']-e['gable_support']) < .2 for e in ends), 'ends': ends},
            'signals': {'iou': iou, 'purity': round(min(.99, iou+.03), 3), 'coverage': round(min(.99, iou+.02), 3), 'edge_score': round(roll.uniform(.5, .95), 3), 'is_concave': False, 'notch_angles_deg': [], 'solidity': 1.0,
                        'topology_match': iou > .87, 'area_m2': record['area_m2'], 'quality_grade': 'A' if iou > .92 else 'B' if iou > .87 else 'C', 'quality_score': round(iou*100, 1), 'straightness': round(roll.uniform(.8, 1), 3),
                        'orthogonality': round(roll.uniform(.85, 1), 3), 'wonky_lines': int(iou < .87), 'warnings': warnings},
            'reflection': {'dominant_angle_deg': record['ridge_angle'], 'straightness_score': round(roll.uniform(.8, 1), 3), 'orthogonality_score': round(roll.uniform(.85, 1), 3), 'parallelism_score': round(roll.uniform(.85, 1), 3),
                           'uncaptured_roof_m2': round(record['area_m2']*(1-iou)*.6, 1), 'false_intrusion_m2': round(record['area_m2']*(1-iou)*.4, 1), 'wonky_edges_count': int(iou < .87), 'critique_items': warnings or ['Nothing stands out.'],
                           'reflection_verdict': 'Consistent with the photograph' if iou > .87 else 'Outline needs a second look', 'recommendations': [] if iou > .87 else ['Redraw the southern edge.']}}


def pictures(cohort, address, item, mesh=True):
    """The photograph, and for the small set the mask and a plain drawing of the model."""
    record = RECORDS[address]
    frame, folder = frame_of(record), OUT/cohort/str(address)
    folder.mkdir(parents=True, exist_ok=True)
    photo = aerial(frame, features(*frame.box), smooth=2 if mesh else 1)
    (folder/'site-clean.png').write_bytes(png(photo))
    if mesh:
        mask = Image.new('L', (512, 512))
        ImageDraw.Draw(mask).polygon([tuple(p) for p in item['ring_pixels']] if item else [(0, 0)]*3, fill=255)
        (folder/'roof-mask.png').write_bytes(png(mask))
        solid = Image.new('RGB', (512, 512), '#eef0ee')
        draw = ImageDraw.Draw(solid)
        for i, part in enumerate(item['parts'] if item else []):
            ring = [(256+(x-y)*13, 330-(x+y)*6-z*16) for (x, y), z in zip(part['ring_meters'], part['ring_z'])]
            draw.polygon(ring, fill=('#b9654a', '#cf8468', '#a4553c', '#d89a80')[i % 4], outline='#5b3022')
        draw.text((8, 490), 'MOCK', fill='#5b3022')
        (folder/'lod2-mesh.png').write_bytes(png(solid))
    return photo


def sheet(cohort, photos):
    wide = min(6, len(photos))
    image = Image.new('RGB', (wide*200, math.ceil(len(photos)/wide)*200), '#ffffff')
    for i, photo in enumerate(photos):
        image.paste(photo.resize((196, 196)), (i % wide*200+2, i//wide*200+2))
    (OUT/cohort/'contact-sheet.png').write_bytes(png(image))


def graph(item, family):
    """The reviewer's own copy of the roof, corner for corner as the page builds it."""
    vertices, at = [], {}
    key = lambda p: tuple(round(v, 5) for v in p[:2])
    faces = []
    for part in item['parts']:
        face = []
        for xy, z in zip(part['ring_meters'], part['ring_z']):
            if key(xy) not in at:
                at[key(xy)] = len(vertices)
                vertices.append([*xy, z])
            face.append(at[key(xy)])
        faces.append(face)
    edges = [{'a': at[key(line['line_meters'][0])], 'b': at[key(line['line_meters'][1])], 'kind': line['kind']} for line in item['rooflines'] if all(key(p) in at for p in line['line_meters'])]
    return {'schema_version': 1, 'vertices': vertices, 'faces': faces, 'edges': edges, 'roof_type': family}


def review(address, item, status, *, notes='', days=3, by='Robin Sample', revision=1, full=False, objects=None, issues=(), cuts=(), checked=None, **more):
    saved = {'status': status, 'notes': notes, 'boundary_verified': status == 'approved' if checked is None else checked, 'rejected_cuts': list(cuts), 'issues': list(issues), 'apex_verified': False,
             'roof_form_verified': False, 'objects_verified': False, 'boundary_signature': boundary_signature(RECORDS[address])}
    if item and (full or objects is not None):
        saved['model_signature'] = model_signature(item['parts'])
    if full:
        family = RECORDS[address]['roof_type']
        saved.update(annotation=graph(item, family), annotation_audit={'passed': True, 'issues': []}, apex_verified=True, roof_form_verified=True)
    if objects is not None:
        saved.update(objects=objects, objects_verified=True, object_reviewed_classes=['solar_panel', 'skylight', 'chimney'])
    saved.update(more)
    saved.update(updated_at=iso(days, 5), updated_by=by, revision=revision)
    earlier = [{**{k: v for k, v in saved.items() if k not in ('history', 'annotation', 'objects')}, 'status': 'needs_adjustment', 'notes': f'Earlier note {n}.', 'revision': n, 'updated_at': iso(days+revision-n, 4), 'updated_by': 'Io'} for n in range(1, revision)]
    return {**saved, 'history': earlier}


def small():
    """Twelve roofs, one for each thing the page has to show."""
    pick = [29790, *[a for a in (900003, 900043) if a in RECORDS]]
    for family in ('hipped', 'gabled', 'flat'):
        pick += [a for a, r in RECORDS.items() if r['roof_type'] == family and r['rooflines'] and a not in pick and a > 900100][:3]
    pick = pick[:11]+[next(a for a, r in RECORDS.items() if not r['rooflines'])]
    predictions = {a: prediction(a) for a in pick}
    if predictions[pick[5]]:  # A model from before versions were kept, one fitted from the outline, and one whose faces don't meet.
        predictions[pick[5]].pop('pipeline_version')
        predictions[pick[5]].pop('geometry_source')
    predictions[pick[6]]['geometry_source'] = 'structural-prior'
    predictions[pick[7]]['parts'][0]['ring_z'] = [z+.8*(i == 0) for i, z in enumerate(predictions[pick[7]]['parts'][0]['ring_z'])]
    predictions[pick[7]]['structure_audit'] = {'passed': False, 'issues': ['non-planar-face', 'disconnected-heights'], 'max_planarity_error_m': .41, 'max_seam_error_m': .8}
    found = {a: objects_on(a) for a in pick}
    decided = [{**o, 'status': 'rejected' if i == 1 else 'confirmed'} for i, o in enumerate(found[pick[0]])]
    cut = [[-3.2, -1.5], [2.4, 3.1]]
    saved = {
        pick[0]: review(pick[0], predictions[pick[0]], 'approved', full=True, objects=decided, revision=3, notes='Ridge and both ends checked against the mock photograph.'),
        pick[1]: review(pick[1], predictions[pick[1]], 'approved', by='Bartholomew Featherstonehaugh-Placeholder the Third'),
        pick[2]: review(pick[2], predictions[pick[2]], 'needs_adjustment', issues=['boundary', 'vegetation'], cuts=[cut, [[0, -4], [0, 4]]], checked=False,
                        notes='The canopy of the big tree was traced as roof along the whole northern side. '*9),
        pick[3]: review(pick[3], predictions[pick[3]], 'rejected', issues=['wrong_building'], checked=False, notes='This is the garage next door.'),
        # Approved, then the outline moved.
        pick[4]: review(pick[4], predictions[pick[4]], 'approved', days=40, boundary_signature='145.0000000,-37.0000000|0.00,0.00;1.00,0.00;1.00,1.00'),
        # Edited, then the model was made again.
        pick[7]: review(pick[7], predictions[pick[7]], 'needs_adjustment', full=True, checked=True, issues=['roof_planes'], days=30, model_signature='0'*64),
        pick[8]: review(pick[8], predictions[pick[8]], 'needs_adjustment', issues=['apex'], checked=True, notes='Ridge sits half a metre too far east.'),
    }
    return pick, predictions, found, saved


def big():
    """Every other captured roof, with the ones that have a saved scene first."""
    scenes = {e['address_id']: e for e in json.loads((ROOT/'data/mock/scene-cohort.json').read_text())}
    entries = list(scenes.values())
    roll = dice('big')
    for address, record in RECORDS.items():
        if address in scenes:
            continue
        # Whole streets are held back, so no street is both learned from and tested on.
        row = HOME.get(address, {}).get('row', 0)
        split = 'test' if row in (1, 5) else 'validation' if row in (3, 7) else 'train'
        entries.append({'address_id': address, 'full_address': record['full_address'], 'category': record['kind'].capitalize(), 'expected_topology': record['roof_type'],
                        'tags': [t for t, on in (('corner lot', roll.random() < .1), ('under trees', roll.random() < .2), ('solar', bool(HOME.get(address, {}).get('solar')))) if on],
                        'split': split, 'spatial_group': f'mock-street-{row}'})
    predictions = {e['address_id']: prediction(e['address_id']) for e in entries}
    found = {a: objects_on(a) for a, p in predictions.items() if p}
    saved = {}
    # Enough answers that the training step has something to learn from: most hips and gables of each split.
    for entry in entries:
        address, item = entry['address_id'], predictions[entry['address_id']]
        chance = roll.random()
        if not item:
            continue
        if RECORDS[address]['roof_type'] in ('hipped', 'gabled') and chance < (.9 if RECORDS[address]['roof_type'] == 'gabled' else .55):
            saved[address] = review(address, item, 'approved', full=True, days=roll.randint(1, 60), by=roll.choice(('Robin Sample', 'Kit Pretend', 'Io')),
                                    objects=[{**o, 'status': 'confirmed' if o['score'] > .7 else 'rejected'} for o in found[address]] if chance < .3 else None)
        elif chance < .72:
            saved[address] = review(address, item, 'needs_adjustment', issues=[roll.choice(('boundary', 'apex', 'roof_planes', 'vegetation'))], days=roll.randint(1, 60), checked=False)
        elif chance < .76:
            saved[address] = review(address, item, 'rejected', issues=['wrong_building'], days=roll.randint(1, 60), checked=False)
    return entries, predictions, found, saved


def write(cohort, title, description, entries, predictions=None, found=None, mesh=False):
    (ROOT/'data/cohorts').mkdir(parents=True, exist_ok=True)
    (ROOT/f'data/cohorts/{cohort}.json').write_text(json.dumps({'name': cohort, 'title': title, 'description': description, 'entries': entries}))
    shutil.rmtree(OUT/cohort, ignore_errors=True)
    if predictions is None:
        return
    (OUT/cohort).mkdir(parents=True)
    (OUT/cohort/'report.json').write_text(json.dumps({'cohort': cohort, 'generated_at': iso(4), 'results': [p for p in predictions.values() if p]}))
    (OUT/cohort/'objects.json').write_text(json.dumps({str(a): {'status': 'complete', 'objects': o} for a, o in found.items()}))
    photos = [pictures(cohort, e['address_id'], predictions[e['address_id']], mesh) for e in entries]
    sheet(cohort, photos[:12])


def learn(cohort):
    shutil.rmtree(ROOT/'data/training'/cohort, ignore_errors=True)
    manifest = export_dataset(cohort)
    return train(manifest['dataset'], ROOT/'data/training'/cohort/manifest['version'])


def main():
    pick, predictions, found, saved = small()
    entries = [{'address_id': a, 'full_address': RECORDS[a]['full_address'], 'category': 'House', 'expected_topology': RECORDS[a]['roof_type'], 'tags': ['benchmark'], 'split': 'train', 'spatial_group': f'mock-{i}'} for i, a in enumerate(pick)]
    write(SMALL, 'Suburban benchmark', 'Mock set. One roof for each thing a reviewer can meet.', entries, predictions, found, mesh=True)
    feedback = {f'{SMALL}:{a}': r for a, r in saved.items()}
    entries, predictions, found, saved = big()
    write(BIG, 'Roof training set', 'Mock set. Every captured roof in the made-up district.', entries, predictions, found)
    feedback.update({f'{BIG}:{a}': r for a, r in saved.items()})
    plain = [a for a, r in RECORDS.items() if r['rooflines']][60:65]
    bare = [{'address_id': a, 'full_address': LONG if not i else RECORDS[a]['full_address'], 'category': 'Unit in a larger building' if not i else 'House', 'tags': ['no photograph']} for i, a in enumerate(plain)]
    # An address on the list whose roof was never captured.
    bare.append({'address_id': 999999, 'full_address': '1 Nowhere Lane, Mooroolbark VIC 3138', 'category': 'House', 'tags': ['no roof']})
    write('mock_no_photographs', 'Homes without photographs', 'Mock set. The roofs were captured, their pictures were not kept.', bare)
    write('mock_nothing_yet', 'Nothing to review yet', 'Mock set with no roofs in it.', [])
    (ROOT/'data/reviews/feedback.json').write_text(json.dumps(feedback))
    print(learn(SMALL)['status'], learn(BIG)['status'])


if __name__ == '__main__':
    main()
