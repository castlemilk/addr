"""Compare map, full-image, address-window and rotation-consensus roofs without editing a scene."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import shapely
from PIL import Image
from shapely.affinity import affine_transform
from shapely.geometry import Point, Polygon, mapping, shape

from ..clahe_detector_experiment import wgs84_to_pixels
from ..roof_attachment import supported_attachments
from ..roof_surface import refine_roof_surface
from ..scene_batch import signature
from ..scene_confidence import geographic
from ..scene_evaluation import match_instances, polygon
from ..scene_experiment import digest
from ..scene_extract import PROMPTS, extract_objects
from ..scene_lot_tags import parcel_groups, parcels_for_scene
from ..scene_roof_diagnostics import canny_edges, edge_distance
from ..scene_training import atomic_json
from ..segmentation import mask_to_polygons
from .address_views import load_view, proposal_from_mask
from .local_refinement import RecordedProposals
from .score_refinement_candidate import filter_proposals


def rotation_consensus(views):
    """Anchor on unrotated masks. Match each other orientation one-to-one, then vote pixel by pixel."""
    base = views[0]
    votes = [[seed.mask] for seed in base]
    for proposals in views[1:]:
        ious = np.zeros((len(base), len(proposals)))
        areas = [int(np.count_nonzero(p.mask)) for p in proposals]
        for i, seed in enumerate(base):
            area = int(np.count_nonzero(seed.mask))
            for j, p in enumerate(proposals):
                if seed.box[2] <= p.box[0] or p.box[2] <= seed.box[0] or seed.box[3] <= p.box[1] or p.box[3] <= seed.box[1]:
                    continue
                intersection = int(np.count_nonzero(seed.mask & p.mask))
                ious[i, j] = intersection / (area + areas[j] - intersection)
        for i, j in match_instances(ious, .5):
            votes[i].append(proposals[j].mask)
    result, audit = [], []
    for seed, masks in zip(base, votes, strict=True):
        selected, reason = seed, 'insufficient_views'
        if len(masks) >= 3:
            mask = np.count_nonzero(masks, axis=0) > len(masks) / 2
            overlap = np.count_nonzero(mask & seed.mask) / np.count_nonzero(mask | seed.mask)
            reason = 'large_disagreement'
            if overlap >= .80:
                selected, reason = proposal_from_mask(mask, seed.score), 'majority'
        result.append(selected)
        audit.append({'supporting_views': len(masks), 'decision': reason})
    return result, audit


def scene_objects(image, config, kind, proposals):
    objects, _ = extract_objects(image, config['scene']['image_sha256'], np.asarray(config['scene']['pixel_to_meters']),
                                 RecordedProposals(proposals, PROMPTS[kind], image.size), kinds=[kind])
    return [{key: o[key] for key in ('id', 'kind', 'ring', 'holes', 'score') if key in o} for o in objects]


def primary_roof(objects, parcel):
    """Largest roof substantially within the uniquely resolved lot. No reference or nearest-roof substitution."""
    eligible = []
    for obj in objects:
        roof = polygon(obj)
        if roof is None:
            continue
        inside = roof.intersection(parcel).area
        if inside >= .85 * roof.area:
            eligible.append((inside, obj['id'], obj))
    return max(eligible, key=lambda row: row[:2])[2] if eligible else None


def touches_seam(obj, crop, size):
    if obj is None:
        return False
    x0, y0, x1, y1 = polygon(obj).bounds
    left, top, right, bottom = crop
    return ((left > 0 and x0 <= left + 1) or (top > 0 and y0 <= top + 1)
            or (right < size[0] and x1 >= right - 1) or (bottom < size[1] and y1 >= bottom - 1))


def metric_polygon(geom, scene):
    frame = np.asarray(scene['pixel_to_meters'])
    return affine_transform(geom, [*frame[:2, 0], *frame[:2, 1], *frame[2]])


def repeated_assembly(seed, base, base_joins, buildings, voted, dino, lot, image, config):
    """Refit an existing attachment only when the rotated views independently recover the same wings."""
    def joined_parts(decisions, objects):
        ids = {r['part_id'] for r in decisions if r['decision'] == 'joined'}
        return [polygon(o) for o in objects if o['id'] in ids]

    def overlap(a, b):
        return a.intersection(b).area / a.union(b).area

    original = joined_parts(base_joins, buildings)
    if not original or base is None:
        return base, {'decision': 'no_prior_attachment'}
    scene = config['scene']
    candidates = [o for o in scene_objects(image, config, 'building', voted)
                  if not touches_seam(o, config['crop'], image.size)]
    center = primary_roof(candidates, lot)
    if center is None or overlap(polygon(seed), polygon(center)) < .8:
        return base, {'decision': 'different_primary'}
    alternate, joins = supported_attachments(center, candidates, dino, lot, image, scene['pixel_to_meters'])
    parts = joined_parts(joins, candidates)
    if len(original) != len(parts):
        return base, {'decision': 'attachments_differ', 'joins': joins}
    pairs = match_instances([[overlap(a,b) for b in parts] for a in original], .8)
    if len(pairs) != len(original):
        return base, {'decision': 'attachments_differ', 'joins': joins}
    before, after = [metric_polygon(polygon(obj), scene) for obj in (base, alternate)]
    if before.interiors or after.interiors:
        return base, {'decision': 'preserve_openings'}
    delta = before.symmetric_difference(after).area / before.area
    shift = before.boundary.hausdorff_distance(after.boundary)
    audit = {'symmetric_change': delta, 'max_shift_m': shift, 'joins': joins}
    if delta > .08 or shift > 1.25:
        return base, {**audit, 'decision': 'large_change'}
    return alternate, {**audit, 'decision': 'repeated_join'}


def photo_eaves(obj, image, scene):
    """Learn roof/background colours either side of a one-metre band. Keep real holes and bounded changes."""
    if obj is None:
        return None, {'decision': 'no_seed'}
    seed = polygon(obj)
    frame = np.asarray(scene['pixel_to_meters'])
    scale = np.linalg.svd(frame[:2], compute_uv=False).max()
    band = max(2, int(np.ceil(1. / scale)))
    x0, y0, x1, y1 = seed.bounds
    left, top = int(np.floor(x0)) - 2 * band, int(np.floor(y0)) - 2 * band
    right, bottom = int(np.ceil(x1)) + 2 * band, int(np.ceil(y1)) + 2 * band
    if left < 0 or top < 0 or right > image.width or bottom > image.height:
        return obj, {'decision': 'insufficient_surround'}
    rgb = np.asarray(image.crop((left, top, right, bottom)))
    # Rings describe pixel edges. Sample native pixel centres; retain holes from the seed below.
    shell = Polygon(seed.exterior)
    interior = shapely.contains_xy(shell, np.arange(left, right)[None, :] + .5,
                                 np.arange(top, bottom)[:, None] + .5).astype(np.uint8)
    inside = cv2.distanceTransform(interior, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    outside = cv2.distanceTransform(1 - interior, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    if np.count_nonzero(inside > band) < 8 or np.count_nonzero(outside > band) < 8:
        return obj, {'decision': 'insufficient_colour_samples'}
    labels = np.where(interior, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    labels[inside > band] = cv2.GC_FGD
    labels[outside > band] = cv2.GC_BGD
    cv2.setRNGSeed(17)
    cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), labels, None, np.zeros((1,65)), np.zeros((1,65)),
                3, cv2.GC_INIT_WITH_MASK)
    regions = mask_to_polygons((labels & 1).astype(bool), min_area_px=8, simplify_px=.8)
    if not regions:
        return obj, {'decision': 'empty_cut'}
    native = affine_transform(max(regions, key=lambda g:g.area), [1, 0, 0, 1, left, top])
    # A rooftop fixture cannot create a new courtyard. Existing courtyards stay open.
    raw = Polygon(native.exterior, [list(h.coords) for h in seed.interiors])
    if not raw.is_valid:
        return obj, {'decision': 'hole_conflict'}
    fitted, _ = refine_roof_surface(Polygon(raw.exterior), image, frame)
    candidate = Polygon(fitted.exterior, raw.interiors)
    if not candidate.is_valid:
        return obj, {'decision': 'invalid_fit'}
    delta = seed.symmetric_difference(candidate).area / seed.area
    shift = metric_polygon(seed, scene).boundary.hausdorff_distance(metric_polygon(candidate, scene).boundary)
    edges = edge_distance(canny_edges(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)))
    if not np.isfinite(edges).all():
        return obj, {'decision': 'no_image_edges'}
    def residual(poly):
        ring = poly.exterior
        pts = shapely.get_coordinates(shapely.line_interpolate_point(ring, np.arange(.25, ring.length, .5)))
        ix = np.clip(np.floor(pts[:, 0] - left).astype(int), 0, edges.shape[1] - 1)
        iy = np.clip(np.floor(pts[:, 1] - top).astype(int), 0, edges.shape[0] - 1)
        return float(edges[iy, ix].mean())
    before, after = residual(seed), residual(candidate)
    audit = {'symmetric_change': float(delta), 'max_shift_m': float(shift),
             'mean_edge_distance_before_px': before, 'mean_edge_distance_after_px': after}
    if shift > 1.25 or delta > .08 or before - after < .10:
        return obj, {**audit, 'decision': 'retained_seed'}
    return {**obj, 'ring': list(candidate.exterior.coords)[:-1],
            'holes': [list(h.coords)[:-1] for h in candidate.interiors]}, {**audit, 'decision': 'refined'}


def outline_metrics(obj, reference, scene):
    ref = metric_polygon(reference, scene)
    if obj is None:
        return {'iou': 0., 'boundary_f1_05m': 0., 'mean_boundary_m': None, 'p95_boundary_m': None,
                'area_m2': 0., 'omitted_m2': ref.area, 'extra_m2': 0.}
    fit = metric_polygon(polygon(obj), scene)
    def distances(source, target):
        samples = []
        for ring in (source.exterior, *source.interiors):
            count = max(1, int(np.ceil(ring.length / .10)))
            points = shapely.line_interpolate_point(ring, (np.arange(count) + .5) / count, normalized=True)
            samples.extend(shapely.distance(points, target.boundary))
        return np.asarray(samples)
    forward, reverse = distances(fit, ref), distances(ref, fit)
    p = fit.boundary.intersection(ref.boundary.buffer(.5)).length / fit.length
    r = ref.boundary.intersection(fit.boundary.buffer(.5)).length / ref.length
    return {'iou': fit.intersection(ref).area / fit.union(ref).area, 'boundary_f1_05m': 2*p*r/(p+r) if p+r else 0.,
            'mean_boundary_m': float((forward.mean() + reverse.mean()) / 2),
            'p95_boundary_m': float(np.percentile(np.r_[forward, reverse], 95)), 'area_m2': fit.area,
            'omitted_m2': ref.difference(fit).area, 'extra_m2': fit.difference(ref).area}


def reference_pixels(geometry, scene):
    g = shape(geometry)
    return Polygon(wgs84_to_pixels(g.exterior.coords, scene), [wgs84_to_pixels(h.coords, scene) for h in g.interiors])


def lot_for(config, root):
    scene = config['scene']
    # The source frame can carry a region for exact cache lookup. No detector or review objects enter allocation.
    latest = json.loads((root / 'data/scenes' / scene['id'] / 'latest.json').read_text())
    if latest['image_sha256'] != scene['image_sha256']:
        raise ValueError('Scene image has changed since inference')
    frame = {**scene, 'region': latest.get('region') or {}}
    parcels, identity, method = parcels_for_scene(frame, root, offline=True)
    matches = [g for g in parcel_groups(frame, parcels)
               if g['geometry'].covers(Point(config['address_lonlat'])) and str(g['lead']['lot']).isdigit()]
    if len(matches) != 1:
        raise ValueError(f'Expected one numbered parcel at the address pin, found {len(matches)}')
    g = matches[0]
    return g['polygon'], {'source': method, 'sha256': identity, 'lots': g['lots'], 'geometry': mapping(g['geometry'])}


def object_layer(whole, image, config, parcel, roof, model):
    scene = config['scene']
    solar = scene_objects(image, config, 'solar_panel', whole['solar_panel'])
    trees = scene_objects(image, config, 'tree', whole['tree'])
    filtered, values = filter_proposals(solar, image, np.asarray(scene['pixel_to_meters']), model)
    retained = {o['id'] for o in filtered}
    def located(obj):
        poly = polygon(obj)
        return {'lot_fraction': poly.intersection(parcel).area / poly.area,
                'roof_fraction': poly.intersection(roof).area / poly.area if roof is not None else None,
                'area_m2': metric_polygon(poly, scene).area}
    return {'solar': [{**o, **located(o), 'kept': o['id'] in retained, 'quality_score': values[o['id']]} for o in solar],
            'trees': [{**o, **located(o)} for o in trees],
            'mask_assignment': 'At least 65% of a solar mask lies on the roof. Tree crowns are assigned by majority area within the lot.'}


def compare_case(directory, references, solar_model, root):
    config = json.loads((directory / 'config.json').read_text())
    if signature(config)[:16] != directory.name:
        raise ValueError('Capture settings do not match their fingerprint')
    scene = config['scene']
    source = root / 'data/scenes' / scene['id'] / (scene['image_sha256'] + '.png')
    if digest(source) != scene['image_sha256']:
        raise ValueError('Source image changed since inference')
    with Image.open(source) as original:
        image = original.convert('RGB')
    parcel, lot = lot_for(config, root)
    whole = load_view(directory, 'whole')
    views = [load_view(directory, f'crop{angle}')['building'] for angle in (0, 90, 180, 270)]
    voted, audit = rotation_consensus(views)
    mapped = json.loads((directory / 'whole.json').read_text())['map_buildings']
    predictions = {k: primary_roof(items, parcel) for k, items in mapped.items()}
    buildings = scene_objects(image, config, 'building', whole['building'])
    predictions['whole_image'] = primary_roof(buildings, parcel)
    reasons = {}
    for name, masks in (('address_window', views[0]), ('rotation_vote', voted)):
        obj = primary_roof(scene_objects(image, config, 'building', masks), parcel)
        if obj is None or touches_seam(obj, config['crop'], image.size):
            reasons[name] = 'window_miss' if obj is None else 'artificial_crop_edge'
            obj = predictions['whole_image']
        predictions[name] = obj
    predictions['photo_eaves'], photo_audit = photo_eaves(predictions['whole_image'], image, scene)
    predictions['supported_assembly'], joins = supported_attachments(
        predictions['whole_image'], buildings, mapped['map_a0_dino'], parcel, image, scene['pixel_to_meters'])
    majorities = [p for p, decision in zip(voted, audit, strict=True) if decision['decision'] == 'majority']
    predictions['repeated_assembly'], repeated = repeated_assembly(
        predictions['whole_image'], predictions['supported_assembly'], joins, buildings, majorities,
        mapped['map_a0_dino'], parcel, image, config)
    # The committed comparison outline first enters here, after every method chose a house using the lot.
    ref = references[str(config['address_id'])]
    target = reference_pixels(ref['geometry'], scene)
    metrics = {name: outline_metrics(obj, target, scene) for name, obj in predictions.items()}
    result = {'case_id': directory.name, 'scene_id': scene['id'], 'address_id': config['address_id'],
              'address': config['address'], 'source_sha256': scene['image_sha256'], 'source_path': str(source),
              'frame': scene, 'pin_xy': config['pin_xy'], 'crop': config['crop'], 'parcel': lot,
              'reference': {'source': ref['source'], 'ring': list(target.exterior.coords)[:-1],
                            'holes': [list(h.coords)[:-1] for h in target.interiors], 'area_m2': metric_polygon(target, scene).area},
              'predictions': predictions, 'scores': metrics, 'fallbacks': reasons, 'vote_decisions': audit,
              'photo_eaves': photo_audit, 'assembly': joins, 'repeated_assembly': repeated}
    if 'solar_panel' in whole:
        roof = polygon(predictions['repeated_assembly']) if predictions['repeated_assembly'] else None
        result['objects'] = object_layer(whole, image, config, parcel, roof, solar_model)
        result['objects']['parent_roof_method'] = 'repeated_assembly'
    return result


def references_for(outlines, corrections):
    source = json.loads(outlines.read_text())
    refs = {str(e['address_id']): {'geometry': e['geometry'], 'source': e['reference_source']} for e in source['entries']}
    for path in corrections:
        row = json.loads(path.read_text())
        refs[str(row['address_id'])] = {'geometry': row['after_geometry'], 'source': row['reference_source']}
    return refs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--views', required=True, type=Path)
    parser.add_argument('--outlines', required=True, type=Path)
    parser.add_argument('--correction', action='append', default=[], type=Path)
    parser.add_argument('--solar-model', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    refs = references_for(args.outlines, args.correction)
    solar = json.loads(args.solar_model.read_text())
    if (signature(solar)[:16] != args.solar_model.parent.name or solar['provenance']['kind'] != 'solar_panel'
            or solar['provenance']['image_context_code'] != digest(Path(__file__).resolve().parents[1] / 'scene_proposal_features.py')):
        raise ValueError('Solar model identity or image feature definition changed')
    args.out.mkdir(parents=True, exist_ok=True)
    cases, features = [], []
    for case, case_id in json.loads((args.views / 'cases.json').read_text()).items():
        row = compare_case(args.views / case_id, refs, solar, Path('.'))
        if case != f'{row["address_id"]}/{row["scene_id"]}':
            raise ValueError('Case index and inference inputs differ')
        atomic_json(args.out / (case_id + '.json'), row)
        cases.append({k: row[k] for k in ('case_id', 'scene_id', 'address_id', 'address', 'scores', 'fallbacks')})
        for name, obj in row['predictions'].items():
            if obj is not None:
                features.append({'type': 'Feature', 'properties': {'address_id': row['address_id'], 'case': case_id,
                                 'scene': row['scene_id'], 'method': name, 'kind': 'building', 'reviewed': False},
                                 'geometry': mapping(geographic(obj, row['frame']))})
        for name in ('solar', 'trees'):
            for obj in row.get('objects', {}).get(name, []):
                features.append({'type': 'Feature', 'properties': {'address_id': row['address_id'], 'case': case_id,
                                 'scene': row['scene_id'], 'kind': obj['kind'], 'reviewed': False,
                                 **{k: obj[k] for k in ('id', 'kept', 'roof_fraction', 'lot_fraction') if k in obj}},
                                 'geometry': mapping(geographic(obj, row['frame']))})
        print(row['address'], row['scene_id'], {k: round(m['iou'], 3) for k, m in row['scores'].items()}, flush=True)
    ml = Path(__file__).resolve().parents[1]
    dependencies = [Path(__file__), Path(__file__).with_name('score_refinement_candidate.py'),
                    *(ml / (s + '.py') for s in ('roof_attachment', 'roof_surface', 'roof_assembly', 'scene_extract',
                                                   'scene_lot_tags', 'scene_evaluation', 'scene_confidence'))]
    atomic_json(args.out / 'results.json', {'cases': cases, 'scoring_code': {p.name: digest(p) for p in dependencies},
                'references': {str(p): digest(p) for p in [args.outlines, *args.correction]},
                'solar_model_sha256': digest(args.solar_model)})
    atomic_json(args.out / 'map.geojson', {'type': 'FeatureCollection', 'features': features})


if __name__ == '__main__':
    main()
