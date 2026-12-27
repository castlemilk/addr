"""Saved scenes for /scenes: one photograph each, its detected objects, and a review in every state the editor shows."""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'lib'))
from workbench import (
    HOMES,
    KNOWN,
    ROOT,
    Frame,
    aerial,
    features,
    iso,
    latest,
    objects,
    region,
    save_review,
    scene,
    sha,
    short,
)

from scripts.ml.scene_batch import signature

COHORT = 'roof_training_250'
# number: which lot, which review. Lots at the eastern end sit in a map square that addr keeps for validation.
ROOFS = {29790: ((0, 0, 5), None), 25218: ((1, 1, 6), 'mixed'), 29501: ((2, 0, 3), 'complete'), 30381: ((3, 0, 11), 'solar'), 30371: ((3, 1, 11), 'complete'),
         30298: ((2, 1, 11), 'complete'), 29761: ((2, 0, 11), None), 29676: ((5, 0, 4), 'new-photo'), 26317: ((5, 1, 2), 'new-model'), 27154: ((1, 1, 9), 'complete'),
         28840: ((4, 1, 2), 'complete'), 28902: ((6, 0, 2), 'complete')}
HOUSES = {'house-30286': ((6, 0, 6), 'lines'), 'house-30296': ((6, 1, 6), 'complete'), 'house-25822': ((3, 0, 5), None), 'house-25833': ((3, 0, 6), 'started'),
          'house-25898': ((4, 1, 5), None), 'house-29790': ((0, 0, 5), None), 'house-31007': ((7, 1, 10), 'mixed'), 'house-31044': ((1, 0, 3), None)}
IDS = {'roof_training_250-30381': {'solar 3/0/10': '87074ebbf8c35ad7', 'house 3/0/10': '086692803f9f8861'}, 'roof_training_250-29676': {'solar 5/0/4': '4912f9426f428be4'},
       'roof_training_250-29501': {'road 2/3': 'e548165f7784e92c'}, 'roof_training_250-30371': {'car 3/1/11': '2099de917748116d'}, 'house-30286': {'house 6/0/6': '37ff5c02f77869d5'},
       'house-25898': {'house 4/1/5': '689ea9979a45b7e3'}, 'house-25822': {'house 3/0/5': '63a9ee5da10ccc41'}}


def title(home):
    return home['address']


def lot(at):
    return KNOWN[at], -108+at[2]*18+9, (at[0]-4)*92+(46 if at[1] else 0)+18


def outline(obj):
    return {'ring': obj['ring'], 'holes': obj.get('holes', [])}


def decide(obj, status, checked=None, **more):
    obj.update(status=status, geometry_reviewed=status == 'confirmed' if checked is None else checked, **more)
    return obj


def reviewed(scene_id, model, how):
    """Turns a fresh copy of the model's objects into a review. The words are what a reviewer might have typed."""
    edited = json.loads(json.dumps(model['objects']))
    roofs = [o for o in edited if o['kind'] == 'building']
    if how == 'started':
        decide(roofs[0], 'confirmed')
        return save_review(scene_id, model, edited, by='Pat Example')
    if how == 'complete':
        for i, obj in enumerate(edited):
            decide(obj, 'rejected' if i % 11 == 10 else 'confirmed', visibility='truncated' if touches(obj, model) else 'full')
            if obj['kind'] == 'building' and obj.get('roof_annotation') and obj['status'] == 'confirmed':
                graph = obj['roof_annotation']
                obj['roof_feedback'] = {'outline': outline(obj), 'family': graph['roof_type'],
                                        'linework': {'vertices': [p[:2] for p in graph['vertices']], 'faces': graph['faces'], 'edges': graph['edges']}}
        return save_review(scene_id, model, edited, revision=2, classes=sorted({o['kind'] for o in edited}-{'building'})+['building'], days=6, history=[
            {'revision': 1, 'model_signature': model['model_signature'], 'objects': model['objects'], 'groups': model['groups'], 'reviewed_classes': [], 'updated_at': iso(8, 3), 'updated_by': 'Kit Pretend'}])
    if how == 'solar':
        for obj in edited:
            if obj['kind'] in ('solar_panel', 'building'):
                decide(obj, 'confirmed')
        return save_review(scene_id, model, edited, classes=['solar_panel', 'building'], days=5)
    if how == 'lines':
        graph = roofs[0]['roof_annotation']
        base = {'vertices': [p[:2] for p in graph['vertices']], 'edges': graph['edges']}
        moved = json.loads(json.dumps(base))
        ridge = next((e for e in moved['edges'] if e['kind'] == 'ridge'), None)
        if ridge:  # Shorten it, so the drawn line stays inside the roof.
            (a, b), v = (ridge['a'], ridge['b']), moved['vertices']
            v[a] = [v[a][0]+(v[b][0]-v[a][0])*.12, v[a][1]+(v[b][1]-v[a][1])*.12]
        roofs[0]['roof_line_edits'] = {'schema_version': 1, 'outline': outline(roofs[0]), 'baseline': base, **moved, 'checked': False, 'notes': 'The ridge stops a little short of the northern wall.'}
        decide(roofs[0], 'needs_adjustment', review_issues=['shape_3d'], notes='Roof lines drawn by eye. Check the northern end again when a sharper photo is in.')
        return save_review(scene_id, model, edited, revision=3, days=1)
    # Every status at once, with a replaced outline, notes, flags, a group of its own and two earlier revisions.
    cars = [o for o in edited if o['kind'] == 'car']
    for i, obj in enumerate(edited):
        if i % 5 in (0, 1):
            decide(obj, 'confirmed')
        elif i % 5 == 2:
            decide(obj, 'rejected', notes='Not there in the photo.')
    for i, obj in enumerate(cars[:3]):
        decide(obj, 'needs_adjustment', review_issues=[['outline'], ['class', 'height'], ['placement']][i], notes='Vehicle is half under a tree.' if not i else '')
    old = next(o for o in roofs if not o.get('structure_kind'))
    new = json.loads(json.dumps(old))
    new['id'] = 'redrawn-'+old['id'][:8]
    decide(new, 'confirmed', derived_from=[old['id']], label='Main roof, redrawn after the verandah was found to be a separate structure with a lower pitch', source='reviewer')
    decide(old, 'superseded', False, replacement_ids=[new['id']])
    edited.append(new)
    for obj in edited:
        if obj.get('parent_id') == old['id']:
            obj['parent_id'] = new['id']
    trees = [o for o in edited if o['kind'] == 'tree']
    for obj in trees:
        obj['group_id'] = 'garden'
    groups = model['groups']+[{'id': 'garden', 'label': 'Garden along the back fence'}]
    first = {'revision': 1, 'model_signature': model['model_signature'], 'objects': model['objects'], 'groups': model['groups'], 'reviewed_classes': [], 'updated_at': iso(12, 2), 'updated_by': 'Bartholomew Featherstonehaugh-Placeholder the Third'}
    second = {**first, 'revision': 2, 'updated_at': iso(11, 5), 'updated_by': 'Io'}
    pending = {o['kind'] for o in edited if o['status'] in ('candidate', 'needs_adjustment')}
    return save_review(scene_id, model, edited, revision=3, classes=sorted({o['kind'] for o in edited}-pending), days=2, groups=groups, history=[first, second])


def touches(obj, model):
    return any(p[0] <= 1 or p[1] <= 1 or p[0] >= model['image_width']-1 or p[1] >= model['image_height']-1 for p in obj['ring'])


def capture(scene_id, name, x, y, pixels, mpp, *, home=None, cohort=None, keep=None, relabel=None, **drawn):
    frame = Frame(x, y, pixels, mpp)
    items = features(*frame.box)
    image = aerial(frame, items, **drawn)
    ids = dict(IDS.get(scene_id, {}))
    if cohort and home:
        ids['house {row}/{side}/{n}'.format(**home)] = 'roof-'+scene_id.split('-')[-1]
    if keep is not None:
        items = [i for i in items if i['key'] in keep]
    found, named = objects(scene_id, frame, items, ids=ids)
    host = named.get('house {row}/{side}/{n}'.format(**home)) if home else None
    found.sort(key=lambda o: o['id'] != host)
    if relabel:
        relabel(found)
    for obj in found:
        # Only the roof the photo was taken for is linked to its address. The rest are for the reviewer to link.
        if obj['id'] != host:
            obj.pop('address_id', None)
    return scene(scene_id, name, frame, image, found, address=home and home['id'], cohort=cohort, place=None if cohort else region(frame, 'google'))


def write_cohort():
    entries = []
    for number, (at, _) in ROOFS.items():
        home, _x, _y = lot(at)
        model = latest(f'{COHORT}-{number}')
        from scripts.ml.scene_split import image_split_audit
        audit = image_split_audit(model, 'train')
        entries.append({'address_id': home['id'], 'full_address': title(home), 'category': 'House', 'tags': ['scene'], 'expected_topology': home['house'] and home['house']['roof'],
                        'split': audit['splits'][0] if len(audit['splits']) == 1 else 'train', 'spatial_group': audit['groups'][0]['group']})
    (ROOT/'data/mock/scene-cohort.json').write_text(json.dumps(entries))


def main():
    shutil.rmtree(ROOT/'data/scenes', ignore_errors=True) if '--fresh' in sys.argv else None
    for number, (at, how) in ROOFS.items():
        home, x, y = lot(at)
        # The eastern lots are photographed a little further east, so the whole picture stays in one map square.
        x = 122 if at[2] == 11 else x
        scene_id = f'{COHORT}-{number}'
        make = lambda **more: capture(scene_id, title(home), x, y, 640, .12, home=home, cohort=COHORT, **more)  # noqa: B023
        if how in ('new-photo', 'new-model'):
            earlier = make(**({'light': .8, 'dry': .6} if how == 'new-photo' else {}))
            edited = json.loads(json.dumps(earlier['objects']))
            for i, obj in enumerate(edited[:12]):
                decide(obj, ('confirmed', 'confirmed', 'rejected')[i % 3])
            now = make(relabel=lambda found: found.pop()) if how == 'new-model' else make()
            save_review(scene_id, now, edited, revision=2, days=20, signature=earlier['model_signature'], groups=earlier['groups'])
        else:
            model = make()
            if how:
                reviewed(scene_id, model, how)
    write_cohort()
    for scene_id, (at, how) in HOUSES.items():
        home, x, y = lot(at)
        model = capture(scene_id, title(home), x, y, 512, .15, home=home, **({'light': .92, 'dry': .4, 'shift': (.6, -.4)} if scene_id == 'house-29790' else {}))
        if how:
            reviewed(scene_id, model, how)
    # Areas somebody drew on the map: many objects, one, none, and names too long for the screen.
    model = capture('map-a31010822250fb97', 'Mock map area around the creek', 20, -52, 512, .24)
    reviewed('map-a31010822250fb97', model, 'started')
    capture('map-102e9a8088525f6a', 'Empty paddock, no objects found', -30, 232, 512, .15, keep=())
    capture('map-b81429472231f83e', 'One roof on its own', -45, 294, 512, .1, keep=('house 7/0/3',))

    # Checked areas past the last street, in map squares that addr learns from, checks with and holds back for the last test.
    for i, (name, x, y) in enumerate((('learning area', 200, -350), ('checking area', 678, 431), ('held-back area', 382, -393), ('second held-back area', 865, 106))):
        model = capture('map-'+short(f'outskirts {i}'), f'Mock outskirts, {name}', x, y, 768, .15)
        reviewed(model['id'], model, 'complete')

    def wordy(found):
        for i, obj in enumerate(found):
            obj['label'] = (f'{obj["label"]} number {i+1} seen from above behind the second fence, partly hidden by the overhanging branches of the tree next door')[:150]
    capture('map-'+short('long'), 'Mock map area with a name that somebody typed without ever stopping to wonder how the list, the heading and the browser tab would cope with so many words', 45, -130, 512, .15, relabel=wordy)
    window()


def window():
    """A planned window: a photo cut for one lot, so the editor knows whose land it is."""
    home, x, y = lot((4, 0, 7))
    keys = list(dict.fromkeys(h['lotKey'] for h in HOMES if h['lot']))
    model = capture('win-69468b2b783cd964', 'Planned window for '+home['address'], x, y, 512, .12, home=home)
    model.pop('model_signature')
    image = (ROOT/'data/scenes'/model['id']/(model['image_sha256']+'.png')).read_bytes()
    from scripts.ml.scene_extract import save_scene
    model = save_scene({**model, 'window_frame': {'version': 'frame-cut-window-v1', 'planned_window_id': short('window'), 'identity': 'lot', 'address_id': home['id'],
                        'lots': [{'address_id': home['id'], 'class': 'own', 'lot': str(keys.index(home['lotKey'])+1), 'pfi': home['lotKey'], 'plan': 'MOCK1', 'share': 1}]}}, image, ROOT)
    reviewed(model['id'], model, 'started')


if __name__ == '__main__':
    main()
    print(len(list((ROOT/'data/scenes').iterdir())), len(HOMES), sha('')[:0], signature({})[:0])
