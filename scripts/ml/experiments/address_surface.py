"""Build a reviewable roof model on a detected footprint and export a closed, metre-scale mesh."""
from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import polygonize, unary_union

from ..roof_structure import audit_roof
from ..roof_topology import clip_support, support_envelopes
from ..roof_wings import wing_candidates
from ..scene_evaluation import polygon
from ..scene_roof import propose_roof
from ..scene_training import atomic_text
from .address_model import metric_polygon
from .address_pair import source


def roof_settings(address_id, database):
    with sqlite3.connect(f'file:{database}?mode=ro&immutable=1', uri=True) as db:
        rows = db.execute("select id,properties from crm_features where address_id=? and kind='roof'", (address_id,))
        reviewed = [(key, props) for key, text in rows if (props := json.loads(text)).get('roof_form_source') == 'reviewer']
    if len(reviewed) != 1:
        raise ValueError('Expected one roof family recorded by a reviewer for this address')
    key, props = reviewed[0]
    return {'feature_id': key, 'family': props['roof_type'], 'material': props.get('roof_material'),
            'eave_m': float(props['eave_height']), 'ridge_m': float(props['ridge_height']), 'heights_verified': False}


def automatic_surface(case, eave, peak):
    scene = case['frame']
    footprint = metric_polygon(polygon(case['predictions']['repeated_assembly']), scene)
    try:
        auto = propose_roof(list(footprint.exterior.coords)[:-1], eave, peak-eave, 'auto', image=source(case),
                            meters_to_pixel=scene['meters_to_pixel'], holes=[list(h.coords)[:-1] for h in footprint.interiors])
    except ValueError as error:
        if 'skeleton could not be constructed' not in str(error):
            raise
        return {'source': case['scene_id'], 'status': 'skeleton_failed', 'reason': str(error)}
    return {'source': case['scene_id'], 'origin': scene['centroid'], 'status': 'built',
            **{k: auto[k] for k in ('parts', 'roof_type', 'audit', 'form_uncertain')}}


def fit_gables(footprint, envelopes, eave, peak, *, registered):
    trials, best = [], None
    for envelope, support in envelopes:
        candidates = (wing_candidates(footprint, eave, peak-eave, support=envelope) if registered
                      else wing_candidates(envelope, eave, peak-eave))
        for parts, detail in candidates:
            if detail['hip_ends']:
                continue
            cut = parts if registered else clip_support(parts, footprint, eave, 'gabled')
            rise = max(max(p['ring_z']) for p in cut) - eave
            if rise <= 0:
                continue
            # Keep the shared slopes and match the actual maximum to the saved estimate.
            fitted = [{'ring_meters': p['coords'], 'ring_z': (eave + (np.asarray(p['ring_z']) - eave)
                       * (peak - eave) / rise).tolist()} for p in cut]
            audit = audit_roof(fitted, footprint, eave)
            trial = {'support': support, 'construction': detail, 'audit': audit, 'faces': len(cut)}
            trials.append(trial)
            if not audit['passed'] or not audit.get('drainage', {}).get('passed'):
                continue
            try:
                mesh = closed_mesh(fitted, footprint)
            except ValueError as error:
                trial['mesh_issue'] = str(error)
                continue
            rank = (len(cut), support['max_support_deviation_m'])
            if best is None or rank < best['rank']:
                best = {'rank': rank, 'roof_type': 'gabled', 'audit': audit, 'form_uncertain': True,
                        'construction': detail, 'parts': fitted, 'mesh': mesh}
    return best, trials


def surfaces(wide, close, pair, database):
    if (pair['primary_case'], pair['other_case'], pair['input_method']) != (wide['case_id'], close['case_id'], 'repeated_assembly'):
        raise ValueError('Registered roof outlines must belong to the two scored captures')
    settings = roof_settings(wide['address_id'], database)
    eave, peak = settings['eave_m'], settings['ridge_m']
    if not 0 < eave < peak or settings['family'] != 'gabled':
        raise ValueError('A recorded gabled roof and positive eave below the ridge are needed for this model')
    scene = wide['frame']
    footprint = metric_polygon(polygon(wide['predictions']['repeated_assembly']), scene)
    envelopes = support_envelopes(footprint)
    models = {key: automatic_surface(case, eave, peak) for key, case in (('automatic_wide', wide), ('automatic_close', close))}
    selected, trials = fit_gables(footprint, envelopes, eave, peak, registered=False)
    if selected is None:
        raise ValueError('No physically valid construction matches the recorded roof family on the wide capture')
    name = 'wide_gables'
    models[name] = selected
    report = {'trials': {name: trials}, 'support_scene': wide['scene_id'], 'footprint_scene': wide['scene_id']}
    agreement = pair.get('vote', {})
    if (pair['registration']['accepted'] and agreement.get('aligned_mask_iou', 0) >= .80
            and agreement.get('local_feature_coverage', 0) >= .65):
        aligned = metric_polygon(polygon(pair['predictions']['registered_other']), scene)
        paired, trials = fit_gables(aligned, envelopes, eave, peak, registered=True)
        report['trials']['registered_close_gables'] = trials
        if paired is not None:
            name, footprint = 'registered_close_gables', aligned
            models[name] = paired
            report['footprint_scene'] = close['scene_id']
    return {**report, 'export_model': name, 'plan_area_m2': footprint.area, 'origin': scene['centroid'],
            'source_images': {r['scene_id']: r['source_sha256'] for r in (wide, close)}, 'settings': settings, 'models': models}


def triangles(part):
    """Triangulate a horizontal projection with its planar heights, including re-entrant corners."""
    xy = np.asarray(part['ring_meters'])
    heights = np.asarray(part['ring_z'])
    matrix = np.c_[xy, np.ones(len(xy))]
    plane, *_ = np.linalg.lstsq(matrix, heights, rcond=None)
    if np.max(np.abs(matrix @ plane - heights)) > .01:
        raise ValueError('Roof face is not planar')
    output = []
    for tri in shapely.constrained_delaunay_triangles(Polygon(xy)).geoms:
        points = np.array(orient(tri, sign=1).exterior.coords[:-1])
        z = np.c_[points, np.ones(3)] @ plane
        output.append(np.c_[points, z].tolist())
    return output


def closed_mesh(parts, footprint):
    # Clip/fitting can leave a T-junction where a continuous plane meets two adjacent faces.
    # Insert every existing roof node on shared segments before triangulating.
    nodes = np.unique(np.round([xy for part in parts for xy in part['ring_meters']], 7), axis=0)
    def noded(points):
        out = []
        points = np.asarray(points)
        for a, b in zip(points, np.roll(points, -1, axis=0), strict=True):
            delta = b-a
            length2 = delta @ delta
            if length2 < 1e-14:
                continue
            t = (nodes-a) @ delta / length2
            on = (t > 1e-7) & (t < 1-1e-7) & (np.linalg.norm(nodes-a-t[:,None]*delta, axis=1) < 3e-6)
            out.append(a.tolist())
            out.extend(nodes[on][np.argsort(t[on])].tolist())
        return out
    groups = defaultdict(list)
    wall_edges = []
    border = footprint.boundary.buffer(4e-6)
    for part in parts:
        coords = np.asarray(part['ring_meters'])
        plane, *_ = np.linalg.lstsq(np.c_[coords, np.ones(len(coords))], part['ring_z'], rcond=None)
        xy = np.array(noded(orient(Polygon(coords), sign=1).exterior.coords[:-1]))
        xyz = np.c_[xy, np.c_[xy, np.ones(len(xy))] @ plane]
        groups['roof'].extend(triangles({'ring_meters': xy, 'ring_z': xyz[:, 2]}))
        for a, b in zip(xyz, np.roll(xyz, -1, axis=0), strict=True):
            if border.covers(LineString([a[:2], b[:2]])):
                low_a, low_b = [*a[:2], 0.], [*b[:2], 0.]
                groups['walls'].extend([[low_a, low_b, b.tolist()], [low_a, b.tolist(), a.tolist()]])
                wall_edges.append(LineString(np.round([a[:2], b[:2]], 5)))
    # A traced eave can contain extra collinear vertices. Build the floor on
    # precisely the wall segments being exported, including courtyard walls.
    floor = unary_union([p for p in polygonize(wall_edges) if footprint.covers(p.representative_point())])
    if (floor.geom_type != 'Polygon' or floor.symmetric_difference(footprint).area > footprint.length * 2e-5
            or floor.boundary.hausdorff_distance(footprint.boundary) > 2e-5):
        raise ValueError('Wall edges leave an open or displaced floor')
    for tri in shapely.constrained_delaunay_triangles(floor).geoms:
        groups['ground'].append([[x, y, 0.] for x, y in orient(tri, sign=-1).exterior.coords[:-1]])
    vertices, index, faces = [], {}, {}
    for name, polys in groups.items():
        faces[name] = []
        for tri in polys:
            ids = []
            for point in tri:
                key = tuple(np.round(point, 5))
                if key not in index:
                    index[key] = len(vertices)
                    vertices.append(list(key))
                ids.append(index[key])
            if len(set(ids)) == 3:
                faces[name].append(ids)
    edges = Counter()
    winding = Counter()
    for rows in faces.values():
        for tri in rows:
            for a,b in zip(tri, tri[1:] + tri[:1], strict=True):
                edges[tuple(sorted((a,b)))] += 1
                winding[(a,b)] += 1
    if not edges or set(edges.values()) != {2} or any(winding[(a,b)] != winding[(b,a)] for a,b in edges):
        raise ValueError('Exported mesh has an open or inconsistently wound edge')
    return {'vertices': vertices, 'faces': faces, 'closed': True, 'triangle_count': sum(map(len, faces.values()))}


def write_obj(path: Path, mesh, origin):
    lines = ['# Address model in metres: X east, Y north, Z up.', f'# Ground origin (lon, lat): {origin["lon"]} {origin["lat"]}']
    lines.extend('v ' + ' '.join(f'{v:.5f}' for v in point) for point in mesh['vertices'])
    for name, faces in mesh['faces'].items():
        lines.append('g ' + name)
        lines.extend('f ' + ' '.join(str(i + 1) for i in tri) for tri in faces)
    atomic_text(path, '\n'.join(lines) + '\n')
