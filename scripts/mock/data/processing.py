"""The district scan for /scenes/processing: squares, roofs with evidence, property addresses and the state of the run."""
import copy
import hashlib
import json
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'lib'))
from shapely.geometry import Polygon, shape
from workbench import (
    HOMES,
    ROOT,
    RUN,
    SPECIAL,
    WORLD,
    Frame,
    aerial,
    days_ago,
    dice,
    features,
    iso,
    lonlat,
    metres,
    objects,
    region,
    save_review,
    scene,
    sha,
    short,
)

from scripts.ml import scene_self_review
from scripts.ml.roof_structure import shared_edges
from scripts.ml.scene_batch import signature
from scripts.ml.scene_confidence import assess, wilson
from scripts.ml.scene_suburb import CLASSES, ownership, tile_plan
from scripts.ml.scene_training import atomic_json
from scripts.ml.tiles import tile_xy_to_lonlat

BASE = ROOT/'data/suburbs/mooroolbark'
CREDIT = 'Mock source, made up'
DONE = [(118442, 80417), (118443, 80417), (118442, 80418), (118443, 80418), (118442, 80416), (118443, 80416), (118442, 80415), (118443, 80415), (118446, 80409),
        (118440, 80408), (118441, 80414), (118443, 80406), (118448, 80406), (118443, 80413), (118442, 80408), (118441, 80408)]
FAILED = {(118441, 80417): (1, 'Imagery unavailable at 19/473766/321669; no partial capture published'),
          (118441, 80416): (3, 'Frozen capture changed'),
          (118444, 80417): (2, 'The detector stopped after 512 seconds without an answer. The square was put back in the queue twice and stopped at the same roof both times, so it now waits for somebody to look at the photograph. Nothing was saved from it.')}
#: Which roof carries an id that one of addr's browser checks opens: nth house, or a key of its own.
IDS = {(118440, 80408): ('container 0', '7fdd138f819cb06c'), (118442, 80417): ('house', '44c724fd3480c167'), (118443, 80413): ('units', '324d3af96371f418'),
       (118443, 80417): ('house', 'e13e7a2dc92197ab'), (118448, 80406): ('shed', 'a9ac352312f48ff9'), (118443, 80406): ('house', '197c06aee5740fb9'), (118446, 80409): ('house', 'cc22cc433bafe31a')}
BOUNDARY = [(118439.7, 80405.6), (118443.2, 80405.1), (118449.4, 80405.8), (118449.1, 80411.3), (118448.2, 80415.6), (118446.5, 80419.2), (118441.3, 80419.4), (118439.4, 80415.2), (118439.9, 80410.4)]


def seen_lines(image, footprint, meters_to_pixel, **_):
    """How many image lines were seen on this roof. Looking for them in a drawing takes minutes and always finds the same."""
    roll = dice('lines {:.1f} {:.1f}'.format(*footprint.centroid.coords[0]))
    return [roll.uniform(.02, .3) if roll.random() < .8 else roll.uniform(.5, 1.4)]*roll.choice((0, 2, 3, 4, 5, 6, 7))


def fold_cost(parts, observations):
    """addr's own comparison of folds and lines, on lines laid beside the folds."""
    lines, seen = [np.asarray(line, dtype=float) for line in shared_edges(parts)], []
    for i, off in enumerate(observations if lines else []):
        a, b = lines[i % len(lines)]
        tangent = (b-a)/max(1e-9, np.linalg.norm(b-a))
        normal = np.array([-tangent[1], tangent[0]])
        seen.append({'points': np.array([a, b])+normal*off, 'tangent': tangent, 'normal': normal, 'length': float(np.linalg.norm(b-a)), 'support': 1.})
    return compare(parts, seen)


compare, scene_self_review.topology_cost, scene_self_review.image_segments = scene_self_review.topology_cost, fold_cost, seen_lines


def grade(sid):
    assess(sid, ROOT)


def scene_id(tile):
    return f'mooroolbark-{RUN[:8]}-17-{tile[0]}-{tile[1]}'


def middle(points):
    return sum(p[0] for p in points)/len(points), sum(p[1] for p in points)/len(points)


def pinned(tile, frame, items):
    if tile not in IDS:
        return {}
    start, oid = IDS[tile]
    reach = frame.half*frame.mpp*.7
    near = [i for i in items if i['key'].startswith(start) and math.hypot(middle(i['ring'])[0]-frame.x, middle(i['ring'])[1]-frame.y) < reach]
    near.sort(key=lambda i: math.hypot(middle(i['ring'])[0]-frame.x, middle(i['ring'])[1]-frame.y))
    if tile == (118442, 80417):  # The roof that a house photograph shows better.
        near = [i for i in items if i['key'] == 'house 3/0/5']
    return {near[0]['key']: oid}


def one(tile):
    """Draw, detect, save and grade one square."""
    boundary = Polygon([tile_xy_to_lonlat(*p, 17) for p in BOUNDARY])
    lon, lat = tile_xy_to_lonlat(tile[0]+.5, tile[1]+.5, 17)
    mpp = 40075016.68557849*math.cos(math.radians(lat))/2**17/1024
    sid, frame = scene_id(tile), Frame(*metres(lon, lat), 1152, mpp)
    items = features(*frame.box)
    image = aerial(frame, items, smooth=1, light=.97)
    ids = pinned(tile, frame, items)
    weak = {'house 3/0/5': .58, 'house 3/0/6': .61, 'house 0/0/5': .6, 'house 6/0/6': .55, 'house 1/1/6': .62}
    found, _ = objects(sid, frame, items, ids=ids, kinds=set(CLASSES), score=weak)
    roll = dice(sid)
    for obj in found:
        obj.pop('address_id', None)
        if obj['kind'] != 'building' or obj['id'] in ids.values():
            continue
        fault = roll.random()
        if fault < .03:
            for key in ('roof_annotation', 'roof_parts', 'roof_lines', 'roof_type'):
                obj.pop(key, None)
            obj['roof_geometry_note'] = 'Roof surface could not be fitted. Review the outline and propose its shape in the editor.'
        elif fault < .05 and obj.get('roof_annotation'):
            obj['roof_annotation']['vertices'][0][2] += 1.6
        elif fault < .06:
            obj['score'] = None
    model = scene(sid, f'Mooroolbark · tile 17/{tile[0]}/{tile[1]}', frame, image, found, place=region(frame, 'google', 19), suburb_run=RUN, analysis_tile=[17, *tile],
                  **owned(found, frame, tile, boundary))
    return sid, tile, model['model_signature'], model['owned_object_ids'], Counter(o['kind'] for o in model['objects'] if o['id'] in set(model['owned_object_ids']))


def owned(found, frame, tile, boundary):
    held = {'objects': found, 'centroid': {'lon': frame.lon, 'lat': frame.lat}, 'pixel_to_meters': frame.to_metres}
    ownership(held, [17, *tile], boundary)
    return {'owned_object_ids': held['owned_object_ids'], 'analysis_core': json.loads(json.dumps(held['analysis_core']))}


def properties():
    """One record per address on its lot, in the shape of the state's property register."""
    lots = {}
    for i, home in enumerate(HOMES):
        if home['lot']:
            lots.setdefault(home['lotKey'], []).append((i, home))
    records = []

    def add(pfi, ring, address=None, key=None, **more):
        props = {'OBJECTID': len(records)+1, 'prop_pfi': str(pfi), 'prop_status': 'A', 'propv_z_level': 'G', 'add_is_primary': 'Y', 'add_source_verified': None}
        if address:
            props.update(add_pfi=str(key), add_property_pfi=str(pfi), add_ezi_address=address, add_locality_name='MOOROOLBARK', add_postcode='3138', **more)
        records.append({'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [ring]}, 'properties': props})
    for n, homes in enumerate(lots.values()):
        for i, home in homes:
            many = len(homes) > 1
            unit = str(homes.index((i, home))+1) if many else None
            road = (unit+'/' if many else '')+home['number']+' '+home['street']
            if (n+3) % 29 == 0:
                add(61000001+n, home['lot'])  # A lot the register has no address for.
                break
            add(61000001+n, home['lot'], road+' MOOROOLBARK 3138', 71000001+i, add_num_road_address=road, **({'add_blg_unit_type': 'UNIT', 'add_blg_unit_id_1': unit} if many else {}))
    # Two buildings past the last mock street: a trade site with two shops, and the lot addr's address test opens.
    west, north = tile_xy_to_lonlat(118440, 80408, 17)
    x, y = metres(west, north)
    for i, west in ((1, x+34), (2, x+71)):  # The wall between the shops runs under one long roof.
        yard = [list(lonlat(*p)) for p in ((west, y-80), (west+37, y-80), (west+37, y-20), (west, y-20), (west, y-80))]
        add(61900000+i, yard, f'SHOP {i}/90 EXAMPLE ROAD MOOROOLBARK 3138', 71900000+i, add_num_road_address=f'{i}/90 EXAMPLE ROAD', add_blg_unit_type='SHOP', add_blg_unit_id_1=str(i), add_complex_name='MOCK TRADE PARK')
    model = json.loads((ROOT/'data/scenes'/scene_id((118446, 80409))/'latest.json').read_text())
    from scripts.ml.scene_confidence import geographic
    roof = geographic(next(o for o in model['objects'] if o['id'] == 'cc22cc433bafe31a'), model).envelope.buffer(.00003).envelope
    add(61900009, [list(p) for p in roof.exterior.coords], '118 SAMPLE STREET MOOROOLBARK 3138', 71900009, add_num_road_address='118 SAMPLE STREET')
    corners = [tile_xy_to_lonlat(*p, 17) for p in BOUNDARY]
    bounds = [min(p[0] for p in corners)-.003, min(p[1] for p in corners)-.003, max(p[0] for p in corners)+.003, max(p[1] for p in corners)+.003]
    out = ROOT/'data/address-evidence/vicmap-property-address.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'type': 'FeatureCollection', 'version': 'property-address-v1', 'source': {'name': CREDIT, 'url': 'http://localhost/mock', 'attribution': CREDIT, 'license': 'Mock'},
                               'bounds': bounds, 'fetched_at': iso(9), 'complete': True, 'features': records, 'dataset_signature': hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()}))
    parcels(lots, bounds)


def parcels(lots, bounds):
    """The land each lot is on. The units share one lot under twelve strips of their own."""
    found = []

    def add(ring, number, plan):
        found.append({'type': 'Feature', 'id': str(len(found)+1), 'geometry': {'type': 'Polygon', 'coordinates': [ring]},
                      'properties': {'pfi': str(51000001+len(found)), 'spi': f'{number}\\{plan}', 'lot': number, 'plan': plan, 'status': 'approved', 'horizontal_uncertainty_m': .4, 'geometry_record_created': None}})
    for n, (key, homes) in enumerate(lots.items()):
        ring = homes[0][1]['lot']
        plan = 'MOCK1'  # The number the property reports use for the same lots.
        if len(homes) == 1:
            add(ring, str(n+1), plan)
            continue
        add(ring, 'CM1', 'MOCKUNITS')
        (west, south), (east, north) = ring[0], ring[2]
        for i in range(len(homes)):
            a, b = west+(east-west)*i/len(homes), west+(east-west)*(i+1)/len(homes)
            add([[a, south], [b, south], [b, north], [a, north], [a, south]], str(i+1), 'MOCKUNITS')
    data = {'type': 'FeatureCollection', 'features': found, 'source': {'name': CREDIT, 'url': 'http://localhost/mock', 'attribution': CREDIT, 'license': 'Mock'}, 'retrieved_at': iso(9), 'bounds': bounds}
    folder = ROOT/'data/scene-parcels'
    folder.mkdir(parents=True, exist_ok=True)
    key = sha('mock parcels')
    atomic_json(folder/f'{key}.json', {'key': key, 'sha256': signature(data), 'data': data})


def run_state(done):
    tiles = tile_plan(Polygon([tile_xy_to_lonlat(*p, 17) for p in BOUNDARY]), focus=(WORLD_FOCUS))
    ring = [list(tile_xy_to_lonlat(*p, 17)) for p in BOUNDARY]
    boundary = {'type': 'FeatureCollection', 'features': [{'type': 'Feature', 'properties': {'name': 'MOOROOLBARK', 'source': CREDIT}, 'geometry': {'type': 'Polygon', 'coordinates': [[*ring, ring[0]]]}}]}
    if not (BASE/'boundary.geojson').exists():
        atomic_json(BASE/'boundary.geojson', boundary)
    folder = BASE/'runs'/RUN
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder/'plan.json', {'version': 1, 'boundary': boundary, 'boundary_source': CREDIT, 'tiles': tiles, 'classes': CLASSES, 'provider': 'google', 'imagery_offset': 2, 'out_px': 512, 'margin_px': 32, 'code': {}, 'weights': {}, 'roof_form': None})
    results, roll = {}, dice('run')
    for sid, tile, version, held, kinds in done:
        report = json.loads((ROOT/'data/scenes'/sid/'confidence.json').read_text())
        results[sid] = {'status': 'complete', 'tile': [17, *tile], 'attempts': 1+(roll.random() < .2), 'model_signature': version, 'objects': dict(kinds),
                        'confidence': dict(Counter(o['band'] for o in report['objects'] if o['object_id'] in set(held))), 'elapsed_seconds': round(roll.uniform(48, 190), 2)}
    for tile, (tries, why) in FAILED.items():
        results[scene_id(tile)] = {'status': 'failed', 'tile': [17, *tile], 'attempts': tries, 'error': why, 'elapsed_seconds': round(roll.uniform(4, 512), 2)}
    current = next(t for t in tiles if tuple(t[1:]) not in DONE and tuple(t[1:]) not in FAILED)
    sid = scene_id(current[1:])
    results[sid] = {'status': 'running', 'tile': current, 'attempts': 1}
    # Process 1 is always there, so the page sees a worker that is alive.
    atomic_json(folder/'run.json', {'status': 'running', 'pid': 1, 'total': len(tiles), 'started_at': days_ago(1, 9), 'updated_at': days_ago(1, 22), 'current': sid, 'results': results,
                                    'counts': dict(Counter(r['status'] for r in results.values()))})
    atomic_json(BASE/'active.json', {'run': RUN})


WORLD_FOCUS = (145.3124, -37.7922)


def reviews():
    """Two squares somebody has worked on: one up to date, one saved against an earlier scan."""
    for tile, stale in (((118442, 80418), False), ((118443, 80416), True)):
        sid = scene_id(tile)
        model = json.loads((ROOT/'data/scenes'/sid/'latest.json').read_text())
        edited = copy.deepcopy(model['objects'])
        for i, obj in enumerate(o for o in edited if o['kind'] == 'building'):
            status = 'confirmed' if i % 7 < 5 else 'rejected' if i % 7 == 5 else 'needs_adjustment'
            if i % 9 == 8:
                continue
            obj.update(status=status, geometry_reviewed=status == 'confirmed')
            if status == 'needs_adjustment':
                obj['review_issues'] = ['outline']
                (x, y) = obj['ring'][0]
                obj['ring'][0] = [min(model['image_width'], max(0, x+(4 if i % 2 else 14))), y]
        # One roof has its address saved by hand, so the list shows that kind of link too.
        from scripts.ml.scene_confidence import geographic
        for obj in (o for o in edited if o['kind'] == 'building' and o['status'] == 'confirmed'):
            at = geographic(obj, model).centroid
            home = next((h for h in HOMES if h['lot'] and Polygon(h['lot']).contains(at)), None)
            if home and not stale:
                obj['address_id'] = home['id']
                break
        if stale:
            earlier = {**copy.deepcopy(model), 'title': model['title']+' (earlier scan)'}
            earlier.pop('model_signature')
            earlier['model_signature'] = hashlib.sha256(json.dumps(earlier, sort_keys=True).encode()).hexdigest()
            (ROOT/'data/scenes'/sid/'models'/(earlier['model_signature']+'.json')).write_text(json.dumps(earlier))
            save_review(sid, model, edited[:40], revision=2, days=15, signature=earlier['model_signature'], groups=[g for g in model['groups'] if g['id'] in {o.get('group_id') for o in edited[:40]}])
        else:
            save_review(sid, model, edited, revision=4, days=1)


def decisions():
    """Address checks somebody saved: one confirmed, one put off, one made before the roof moved."""
    from scripts.ml.address_resolution import context, location, save
    for file in (ROOT/'data/address-evidence/decisions').glob('*.json'):
        file.unlink()
    sid = scene_id((118442, 80416))
    found = [o['id'] for o in json.loads((ROOT/'data/scenes'/sid/'latest.json').read_text())['objects'] if o['kind'] == 'building']
    left = ['confirm', 'defer', 'stale']
    for oid in found:
        now = context(ROOT, sid, oid)
        if not left:
            break
        if not now['evidence']['candidates'] or now['evidence'].get('partial'):
            continue
        todo = left.pop(0)
        first = now['evidence']['candidates'][0]
        body = {'scene_id': sid, 'object_id': oid, 'binding': now['binding'], 'revision': 0}
        if todo == 'defer':
            save(ROOT, {**body, 'action': 'defer', 'note': 'Waiting for the mock title plan. Two letterboxes stand at this gate.'}, 'Kit Pretend')
            continue
        save(ROOT, {**body, 'action': 'confirm', 'scope': 'site', 'address_keys': [first['property_pfi']+'/'+first['address_pfi']], 'source_kind': 'local_knowledge', 'note': 'Read off the mock letterbox from the footpath.'}, 'Robin Sample')
        if todo == 'stale':
            file = location(ROOT, sid, oid)
            saved = json.loads(file.read_text())
            saved['current']['binding'] = saved['history'][0]['binding'] = '0'*64
            file.write_text(json.dumps(saved))


def calibration():
    profile = json.loads((ROOT/'data/scenes'/scene_id(DONE[0])/'confidence.json').read_text())['profile']
    strata = {f'{profile}:{band}': {'profile': profile, 'band': band, 'samples': [], 'groups': groups, 'successes': wins, 'interval': wilson(wins, groups) if groups >= 20 else None}
              for band, groups, wins in (('low', 7, 3), ('medium', 22, 16), ('high', 26, 25))}
    atomic_json(BASE/'calibration.json', {'version': 'roof-evidence-v1', 'assessed_at': iso(4), 'dataset_version': short('dataset'), 'eligible_validation_layers': 9, 'minimum_groups': 20, 'confidence_level': .95,
                                          'strata': strata, 'target': 'Mock figures, made up.', 'method': 'Mock figures, made up.', 'source': 'http://localhost/mock'})


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE/'confidence.sqlite').unlink(missing_ok=True)
    with ProcessPoolExecutor(3) as pool:
        done = list(pool.map(one, DONE))
        others = [p.name for p in sorted((ROOT/'data/scenes').iterdir()) if p.name.split('-')[0] in ('house', 'map', 'win', 'roof_training_250') and (p/'latest.json').exists()]
        list(pool.map(grade, [d[0] for d in done]+others))
    reviews()
    run_state(done)
    properties()
    decisions()
    calibration()


if __name__ == '__main__':
    main()
    assert SPECIAL and WORLD and shape
