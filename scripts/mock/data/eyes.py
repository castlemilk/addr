"""What the review queues read. Hidden roofs and lot tags come from addr's own builders; the hints are written here."""
import json
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'lib'))
from shapely.geometry import shape
from workbench import ROOT, dice, iso, latest, sha, short

from scripts.ml import cross_capture, eyes_index, scene_lot_tags
from scripts.ml.building_addresses import load_index
from scripts.ml.scene_confidence import query, wilson
from scripts.ml.scene_roof_observations import SCOPE, _identity
from scripts.ml.scene_training import atomic_json

TILE = 'mooroolbark-50011498-17-'
NOTE = 'Mock hint, made up'
KINDS = {'shipping-container': 'strong', 'shed': 'moderate', 'water-tank': 'strong', 'shade-sail': 'weak'}
FLAGS = {
    'tree-like': lambda r, a: {'exg_green_share': .72, 'solidity': .81, 'tree_overlap_iou': .44, 'texture': 21},
    'secondary-structure': lambda r, a: {'source': 'vicmap-property', 'property_pfi': '61000007', 'area_m2': a, 'largest_same_property_area': 171.4, 'ratio': round(a/171.4, 2)},
    'non-residential-context': lambda r, a: {'poi_within_30m': [{'name': 'Example Grocer', 'category': 'supermarket', 'distance_m': 12.4}], 'landuse': [{'tag': 'commercial', 'name': 'Mock trade park', 'distance_m': 3}],
                                             'address_kind': 'commercial_address', 'site_names': ['MOCK TRADE PARK'], 'area_m2': a}}


def url(sid, oid):
    return f'/scenes?scene={sid}&object={oid}&kind=building&status=all&layer=model'


def roofs():
    base = json.loads((ROOT/'data/suburbs/mooroolbark/runs/50011498c0de0014/plan.json').read_text())['boundary']['features'][0]['geometry']['coordinates'][0]
    xs, ys = [p[0] for p in base], [p[1] for p in base]
    found = [{**f['properties'], 'shape': shape(f['geometry'])} for f in query([min(xs), min(ys), max(xs), max(ys)], ROOT)['features']]
    return sorted(({**p, 'key_': p['scene_id']+'/'+p['object_id']} for p in found), key=lambda p: short(p['key_']))


def hints(models):
    """Rows for every kind of badge, some of them made for an earlier photo or under earlier rules."""
    rows = []

    def put(sid, obj, version, payload, signature=None):
        rows.append({'scene_id': sid, 'object_id': obj['id'], 'model_signature': signature or models[sid]['model_signature'], 'version': version, 'payload': {'version': version, 'note': NOTE, **payload}})
    for sid, model in models.items():
        for obj in model['objects']:
            roll, area = dice('hint '+obj['id']), obj['model']['area_m2']
            if obj['kind'] == 'building':
                sub = obj.get('structure_kind')
                small = area < 40
                flags = ['secondary-structure'] if small else ['non-residential-context'] if area > 400 else ['tree-like'] if roll.random() < .05 else []
                put(sid, obj, 'building-flags-v2', {'class_hints': {'flags': [{'flag': f, 'evidence': FLAGS[f](roll, area)} for f in flags],
                                                    'class_hint': 'outbuilding' if small else 'commercial' if area > 400 else 'tree-like' if flags else 'house'}})
                if small:
                    kind = sub or ('fragment' if roll.random() < .5 else 'outbuilding')
                    put(sid, obj, 'structure-kinds-v3' if roll.random() < .8 else 'structure-kinds-v2', {'sub_kind': kind, 'confidence': KINDS.get(kind, 'weak'), 'rule': 'mock-size-rule', 'evidence': {
                        'geometry': {'rect_width_m': obj['model']['width_m'], 'rect_length_m': obj['model']['length_m'], 'area_m2': area}, 'appearance': {'rib_anisotropy': .41}, 'context': {'attached_to_larger_roof': False}}})
                elif roll.random() < .12:
                    codes = [('noisy_outline', 'review', 'Mock hint: 31 corners along 42 m of edge; roof edges are usually straight.', {'vertices': 31, 'perimeter_m': 42.1}),
                             ('spans_lots', 'context', 'Mock hint: this outline stands on two lots.', {'share': .31})]
                    ring = [[round(x+.6, 2), round(y+.4, 2)] for x, y in obj['ring']]
                    put(sid, obj, 'object-hints-v2', {'hints': [dict(zip(('code', 'severity', 'sentence', 'evidence'), c)) for c in codes[:1+(roll.random() < .4)]],
                                                      'squared_candidate': {'ring': ring, 'iou': .93, 'hausdorff_m': .4, 'refused': None} if roll.random() < .7 else {'ring': None, 'refused': 'Mock refusal: the edges follow no common direction.'}})
            elif obj['kind'] == 'solar_panel' and roll.random() < .4:
                put(sid, obj, 'object-hints-v1', {'hints': [{'code': 'colour_check', 'severity': 'context', 'sentence': 'Mock hint: darker than the roof around it.', 'evidence': {'darkness': .62}}], 'squared_candidate': None}, sha('earlier photo'))
            elif obj['kind'] == 'pool' and roll.random() < .5:
                put(sid, obj, 'object-hints-v2', {'hints': [{'code': 'pool_not_blue', 'severity': 'review', 'sentence': 'Mock hint: this pool reads green.', 'evidence': {'blue_share': .12}}], 'squared_candidate': None})
    return rows


def labels(found):
    """The machine's label for some roofs. Those it is sure of make the Machine labelled queue."""
    rows = []
    for i, p in enumerate(sorted(found, key=lambda p: short('label '+p['key_']))[:150]):
        roll = dice('label '+p['key_'])
        tier = ('auto', 'auto', 'auto', 'assist', 'review')[i % 5]
        kind = 'shed' if p['area_m2'] < 40 else None
        judged = (0, 9, 24)[i % 3]
        won = round(judged*.8)
        low, high = wilson(won, judged) or (None, None)
        sure = round(roll.uniform(*{'auto': (.86, .99), 'assist': (.6, .85), 'review': (.2, .6)}[tier]), 3)
        payload = {'tier': tier, 'confidence': sure, 'note': NOTE, 'reasons': ['small footprint beside the driveway'] if kind else ['four clear eaves', 'one lot, one address'],
                   'machine_label': {'kind': 'building', 'structure_sub_kind': kind, 'class_hint': 'outbuilding' if kind else 'house', 'roof_form': 'flat' if kind else 'pitched', 'roof_type': 'flat' if kind else 'hipped'},
                   'signals': {'review': {'status': (None, 'confirmed', None, 'rejected', 'needs_adjustment', None, None)[i % 7]}}}
        version = 'decision-policy-v2' if i % 6 else 'decision-policy-v1'
        if version.endswith('2'):
            payload.update(interval={'kind': 'wilson-95', 'stratum': f'{tier}/{kind or "house"}', 'confirmed': won, 'judged': judged, 'lower': low, 'upper': high, 'note': NOTE},
                           score_interval={'lower': round(max(0, sure-.06), 3), 'upper': round(min(1, sure+.03), 3), 'note': NOTE})
        rows.append({'scene_id': p['scene_id'], 'object_id': p['object_id'], 'version': version, 'payload': payload})
    return rows


def second_looks(found):
    """Checks behind one roof's evidence panel: a human reference, geometry diagnostics, a trial band and corrected lines."""
    tables = {name: [] for name in ('references', 'agreement', 'roof_diagnostics', 'shadow_bands', 'line_corrections')}
    for i, p in enumerate(found[:120]):
        at = {'scene_id': p['scene_id'], 'object_id': p['object_id']}
        signed = {**at, 'model_signature': p['model_signature'], 'version': 'mock-v1'}
        tables['shadow_bands'].append({**signed, 'payload': {'band_v2': ('low', 'medium', 'high')[i % 3]}})
        failed = i % 13 == 12
        tables['roof_diagnostics'].append({**signed, 'payload': {'error': 'Mock failure: the outline crosses itself.'} if failed else {
            'topology': {'after': {'physical_planes': 2+i % 5, 'crease_runs': 1+i % 6, 'short_junction_links': i % 3}}, 'line_refinement': {'matched_edges': i % 5, 'detected_segments': 3+i % 7, 'reason': 'supported-lines'},
            'crease_contrast': {'share_ge_threshold': .4+(i % 5)*.1}, 'edge_support': {'original': {'unsupported_fraction': .05*(i % 6)}}, 'recomputed_matches_stored': i % 4 > 0}})
        if i % 3 == 0:
            tier, ref = ('T1', 'T2')[i % 2], short('ref '+p['key_'])
            tables['references'].append({'ref_id': ref, 'tier': tier, 'source_kind': 'mock', **at, 'version': 'mock-v1', 'payload': {'note': NOTE}})
            tables['agreement'].append({'ref_id': ref, **signed, 'payload': {'ref_tier': tier, 'iou': .55+(i % 9)*.05, 'hausdorff_m': .3+(i % 7)*.2, 'roof_type_match': i % 4 > 0, 'line_precision': .8, 'line_recall': None if i % 6 else .7,
                                                                             'image_identity': ('same_image', 'different_image', 'unknown')[i % 3]}})
        if i % 10 == 0:
            tables['line_corrections'].append({**signed, 'review_revision': 1+i % 3, 'payload': {'review_revision': 1+i % 3, 'ref_checked': i % 20 == 0, 'line_precision': .75, 'line_recall': .6, 'n_model_lines': 5, 'n_ref_edges': 6, 'count_ratio': .83, 'topology_ref': {'n_components': 1}}})
    return tables


def plan(found):
    """The calibration sample: one band with enough reviews for an interval, one still short, one too small to get there."""
    folder = ROOT/'data/reviews/eyes/calibration'
    counted, stale = TILE+'118442-80418', TILE+'118443-80416'
    want = {'medium': (46, 26), 'high': (31, 9), 'low': (13, 2)}
    rows, names, register = [], {}, load_index(ROOT)
    for band, (total, reviewed) in want.items():
        mine = [p for p in found if p['band'] == band]
        picked = [p for p in mine if p['scene_id'] == counted][:reviewed]+[p for p in mine if p['scene_id'] == stale][:2]
        picked += [p for p in mine if p not in picked and p['scene_id'].startswith(TILE) and p['scene_id'] not in (counted, stale)][:total-len(picked)]
        for i, p in enumerate(picked):
            rows.append({'band': band, 'group': f'z17:{118300+i}:{80400+len(rows)}', 'scene_id': p['scene_id'], 'object_id': p['object_id'], 'review_url': url(p['scene_id'], p['object_id']), 'area_m2': p['area_m2'], 'detector_score': p['detector_score']})
            address = register.match(p['shape']).get('full_address')
            if address:
                names[p['key_']] = {'full_address': address, 'address_id': None}
    rows.append({'band': 'low', 'group': 'z17:118399:80499', 'scene_id': TILE+'118499-80499', 'object_id': 'gone', 'review_url': None, 'area_m2': None, 'detector_score': None})
    for name, listed, days in (('calibration', rows, 5), ('calibration, nothing sampled', [], 40)):
        pid = short(name)
        write(folder/pid/'plan.json', {'version': 'reference-calibration-v2', 'plan_id': pid, 'created_at': iso(days), 'policy': 'Mock sample, made up', 'statement': 'Mock sample. No figure here was measured.', 'iou_success': .85,
                                                  'label_budget': {'per_band_minimum': 20}, 'bands': ['low', 'medium', 'high'], 'rows': listed})
        write(folder/pid/'addresses.json', {'resolved': names})


def observations():
    """Notes an assistant left beside a roof. addr reads them by what they say about the exact photo and outline."""
    for sid, oid, words in (('house-30286', '37ff5c02f77869d5', ['Mock note: the southern hip is clear. The northern end is under a tree.', 'Mock note, second look: nothing new in the enhanced view.']), ('roof_training_250-29790', 'roof-29790', ['Mock note: a plain gable. The panels sit on its eastern side.'])):
        review = sha('review '+sid)
        folder = ROOT/'data/reviews/eyes/roof-review'/review/'observations'
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob('*.json'):
            old.unlink()
        for i, text in enumerate(words):
            note = {'version': 'roof-agent-observation-v1', 'tier': 3, 'training_eligible': False, 'human_approval': False, 'review_id': review, 'identity': _identity(ROOT, sid, oid), 'scope': SCOPE,
                    'agent': 'Mock assistant', 'summary': text, 'observation': text, 'uncertainty': 'The drawing has no texture to read.', 'recommendation': 'Check the far end.'}
            key = sha(json.dumps(note, sort_keys=True, separators=(',', ':')))
            (folder/f'{key}.json').write_text(json.dumps({**note, 'observation_id': key, 'recorded_at': iso(3-i, 4)}))


def small_roofs(models):
    """The split and the run that the small-roof count joins to the reviewer's decisions."""
    base = ROOT/'data/reviews/eyes/training/sam3-mac'
    judged = [sid for sid in models if sid.startswith(TILE) and sid[len(TILE):] in ('118442-80418', '118442-80417', '118443-80417', '118442-80416', '118441-80414', '118443-80418', '118442-80415', '118446-80409')]
    images = [{'id': i+1, 'scene_id': sid, 'sha256': models[sid]['image_sha256']} for i, sid in enumerate(judged)]
    notes = []
    for image in images:
        for obj in models[image['scene_id']]['objects']:
            if obj['kind'] == 'building' and 4 <= obj['model']['area_m2'] < 25:
                notes.append({'id': len(notes)+1, 'image_id': image['id'], 'object_id': obj['id'], 'provenance': 'machine_pseudo', 'area_m2': obj['model']['area_m2']})
    split = json.dumps({'images': images, 'annotations': notes})
    (base/'mock-dataset').mkdir(parents=True, exist_ok=True)
    (base/'mock-dataset/test.json').write_text(split)
    write(base/'round4/r4-combo-seed1/reference-eval-v2/context.json', {'dataset': 'data/reviews/eyes/training/sam3-mac/mock-dataset', 'split': 'test', 'meta': {'split_file_sha256': sha(split)}, 'refs': {},
                                                                                'images': {str(i['id']): {'scene_id': i['scene_id'], 'pseudo_ids': [a['id'] for a in notes if a['image_id'] == i['id']]} for i in images}})
    write(base/'round5/RULES.json', {'version': 'sam3-round5-rules-v1', 'note': 'Mock rules file, made up'})
    prior = [[TILE+'118440-80408', o['id'], o['model']['area_m2']] for o in models[TILE+'118440-80408']['objects'] if o['kind'] == 'building' and o['model']['area_m2'] < 25][:6]
    write(ROOT/'data/references/eyes-checkpoints/REVIEW-SET-2026-09-29.json', {'groups': {'small_roof_detections_test_tiles': prior}})
    decide(judged[:7], notes, images)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, value)


def decide(scenes, notes, images):
    """Decisions on sheds and tanks: most typed in the editor, two from an assistant that wait for the reviewer."""
    where = {i['id']: i['scene_id'] for i in images}
    for n, sid in enumerate(scenes):
        path = ROOT/'data/scenes'/sid/'review.json'
        model = latest(sid)
        review = json.loads(path.read_text()) if path.exists() else {'revision': 0, 'model_signature': model['model_signature'], 'objects': json.loads(json.dumps(model['objects'])), 'groups': model['groups'], 'reviewed_classes': [], 'history': []}
        if review.get('updated_by') == 'local':
            continue  # These decisions are in from an earlier run.
        small = [a['object_id'] for a in notes if where[a['image_id']] == sid]
        for i, oid in enumerate(small[:7 if n else 60]):
            obj = next(o for o in review['objects'] if o['id'] == oid)
            if i == 6 and n:
                obj.update(status='confirmed', geometry_reviewed=True, notes='Assistant visually traced this outline. Mock note.')
                obj.pop('review_issues', None)
            elif i % 4 < 3:
                obj.update(status='rejected' if i % 4 == 2 else 'confirmed', geometry_reviewed=i % 4 != 2)
                obj.pop('review_issues', None)
        review.update(revision=review['revision']+1, updated_at=iso(1, 6), updated_by='local')
        path.write_text(json.dumps(review))


def main():
    models = {p.name: latest(p.name) for p in sorted((ROOT/'data/scenes').iterdir()) if p.name.split('-')[0] in ('house', 'map', 'win', 'roof_training_250', 'mooroolbark') and (p/'latest.json').exists()}
    with closing(eyes_index.connection(ROOT)) as db:
        eyes_index.ensure_schema(db)
        for table in ('cross_capture', 'object_quality', 'decision_policy', 'shadow_bands', 'roof_diagnostics', 'references', 'agreement', 'line_corrections'):
            db.execute(f'DELETE FROM "{table}"')
        db.commit()
    observations()
    small_roofs(models)
    found = roofs()
    cross_capture.build(ROOT)
    scene_lot_tags.run([s for s in models if not s.startswith(TILE)]+[TILE+'118442-80417', TILE+'118443-80413'], ROOT, offline=True, write=True)
    with closing(eyes_index.connection(ROOT)) as db:
        eyes_index.replace_rows(db, 'object_quality', hints(models))
        eyes_index.replace_rows(db, 'decision_policy', labels(found))
        for table, rows in second_looks(found).items():
            eyes_index.replace_rows(db, table, rows)
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    plan(found)


if __name__ == '__main__':
    main()
