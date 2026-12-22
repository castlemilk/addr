"""Register two actual address captures and compare roofs on a single canonical map frame."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import shapely
from PIL import Image
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, mapping

from ..clahe_detector_experiment import wgs84_to_pixels
from ..roof_surface import refine_roof_surface
from ..scene_confidence import geographic
from ..scene_evaluation import IOU_THRESHOLD, match_instances, polygon
from ..scene_experiment import digest
from ..scene_lot_tags import inverse_projection
from ..scene_stack import register_capture
from ..scene_training import atomic_json
from ..segmentation import mask_to_polygons
from .address_model import metric_polygon, outline_metrics


def registration(primary_frame, primary, other_frame, other):
    """Register the larger view onto the other grid. OpenCV integer samples are pixel centres."""
    w, h = primary.size
    points = np.float64([[.5, .5], [w - .5, .5], [.5, h - .5]])
    project = inverse_projection(primary_frame)
    dest = np.array(wgs84_to_pixels([project(*p) for p in points], other_frame))
    geographic_transform = cv2.getAffineTransform((points - .5).astype('float32'), (dest - .5).astype('float32'))
    prior = cv2.warpAffine(np.asarray(primary), geographic_transform, other.size)
    _, valid, report = register_capture(other, Image.fromarray(prior))
    if not report['accepted']:
        return None, None, report
    matrix = np.vstack([report['transform'], [0., 0., 1.]]) @ np.vstack([geographic_transform, [0., 0., 1.]])
    source_valid = cv2.warpAffine(np.ones(primary.size[::-1], np.uint8), matrix[:2], other.size, flags=cv2.INTER_NEAREST)
    supported = cv2.warpAffine((valid & source_valid.astype(bool)).astype(np.uint8),
                               np.linalg.inv(matrix)[:2], primary.size, flags=cv2.INTER_NEAREST).astype(bool)
    # Convert centre-to-centre sampling coordinates back to polygon edge coordinates.
    half = np.array([[1., 0., .5], [0., 1., .5], [0., 0., 1.]])
    return half @ matrix @ np.linalg.inv(half), supported, report


def project_polygon(poly, matrix):
    return affine_transform(poly, [*matrix[0, :2], *matrix[1, :2], *matrix[:2, 2]])


def blend(primary, other, image, scene, supported):
    """Average nearby signed boundaries only in the portion supported by local image matches."""
    seed = polygon(primary)
    region = seed.envelope.union(other.envelope).bounds
    left, top = np.maximum(np.floor(region[:2]).astype(int) - 8, 0)
    right, bottom = np.minimum(np.ceil(region[2:]).astype(int) + 8, image.size)
    xs, ys = np.arange(left, right)[None, :] + .5, np.arange(top, bottom)[:, None] + .5
    mask = shapely.contains_xy(Polygon(seed.exterior), xs, ys)
    alt = shapely.contains_xy(Polygon(other.exterior), xs, ys)
    iou = np.count_nonzero(mask & alt) / max(1, np.count_nonzero(mask | alt))
    valid = supported[top:bottom, left:right]
    coverage = np.count_nonzero(valid & mask) / max(1, np.count_nonzero(mask))
    audit = {'aligned_mask_iou': float(iou), 'local_feature_coverage': float(coverage)}
    if iou < .75 or coverage < .65:
        return primary, {**audit, 'decision': 'insufficient_agreement'}
    def signed(binary):
        u8 = binary.astype(np.uint8)
        return (cv2.distanceTransform(u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) -
                cv2.distanceTransform(1-u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE))
    a, b = signed(mask), signed(alt)
    frame = np.asarray(scene['pixel_to_meters'])
    scale = np.linalg.svd(frame[:2], compute_uv=False).max()
    allowed = valid & (np.abs(a - b) * scale <= 1.25)
    combined = np.where(allowed, (a + b) >= 0, mask)
    pieces = mask_to_polygons(combined, min_area_px=1, simplify_px=.8)
    if len(pieces) != 1:
        return primary, {**audit, 'decision': 'components_disagree'}
    translated = affine_transform(Polygon(pieces[0].exterior), [1, 0, 0, 1, left, top])
    fitted, _ = refine_roof_surface(translated, image, frame)
    final = Polygon(fitted.exterior, seed.interiors)
    if not final.is_valid:
        return primary, {**audit, 'decision': 'hole_conflict'}
    shift = metric_polygon(final, scene).boundary.hausdorff_distance(metric_polygon(seed, scene).boundary)
    delta = final.symmetric_difference(seed).area / seed.area
    audit.update(max_shift_m=float(shift), symmetric_change=float(delta))
    if shift > 1.25 or delta > .08:
        return primary, {**audit, 'decision': 'large_change'}
    return {**primary, 'ring': list(final.exterior.coords)[:-1]}, {**audit, 'decision': 'combined'}


def source(row):
    path = Path(row['source_path'])
    if digest(path) != row['source_sha256']:
        raise ValueError('Source image changed since the comparison')
    with Image.open(path) as original:
        return original.convert('RGB')


def support_fraction(poly, valid):
    height, width = valid.shape
    left, top = np.maximum(np.floor(poly.bounds[:2]).astype(int), 0)
    right, bottom = np.minimum(np.ceil(poly.bounds[2:]).astype(int), (width, height))
    if right <= left or bottom <= top:
        return 0.
    inside = shapely.contains_xy(poly, np.arange(left, right)[None, :] + .5,
                                np.arange(top, bottom)[:, None] + .5)
    pixels = np.count_nonzero(inside & valid[top:bottom, left:right])
    return min(1., pixels / poly.area)


def object_agreement(primary, other, other_to_primary, valid):
    """Match objects once within a class and within the portion with local registration support."""
    def records(objects, transform):
        rows = []
        for obj in objects:
            if not obj.get('kept', True):
                continue
            poly = project_polygon(polygon(obj), transform)
            rows.append((poly, {'id': obj['id'], 'support_fraction': support_fraction(poly, valid),
                                'on_lot': obj['lot_fraction'] >= .5,
                                'on_roof': obj['roof_fraction'] is not None and obj['roof_fraction'] >= .65}))
        return rows
    result = {}
    for kind in ('solar', 'trees'):
        left = records(primary[kind], np.eye(3))
        right = records(other[kind], other_to_primary)
        overlaps = np.zeros((len(left), len(right)))
        for i, (a, ar) in enumerate(left):
            for j, (b, br) in enumerate(right):
                if min(ar['support_fraction'], br['support_fraction']) >= .65 and a.intersects(b):
                    overlaps[i, j] = a.intersection(b).area / a.union(b).area
        pairs = [{'primary': left[i][1]['id'], 'other': right[j][1]['id'], 'iou': float(overlaps[i, j]),
                  'both_on_lot': left[i][1]['on_lot'] and right[j][1]['on_lot'],
                  'both_on_roof': left[i][1]['on_roof'] and right[j][1]['on_roof']}
                 for i, j in match_instances(overlaps, IOU_THRESHOLD)]
        result[kind] = {'matches': pairs, 'primary': [r for _, r in left], 'other': [r for _, r in right]}
    return {'min_iou': IOU_THRESHOLD, 'min_registered_fraction': .65, **result}


def compare(primary, other, method='whole_image'):
    if primary['address_id'] != other['address_id'] or primary['source_sha256'] == other['source_sha256']:
        raise ValueError('Two different source images of the same address are required')
    image, second = source(primary), source(other)
    matrix, supported, align = registration(primary['frame'], image, other['frame'], second)
    result = {'primary_case': primary['case_id'], 'other_case': other['case_id'], 'input_method': method,
              'address_id': primary['address_id'], 'registration': align, 'code': digest(Path(__file__))}
    first = primary['predictions'][method]
    second_roof = other['predictions'][method]
    if matrix is None or first is None or second_roof is None:
        return {**result, 'status': 'unavailable'}
    inverse = np.linalg.inv(matrix)
    if 'objects' in primary and 'objects' in other:
        result['object_agreement'] = object_agreement(primary['objects'], other['objects'], inverse, supported)
    secondary = project_polygon(polygon(second_roof), inverse)
    fused, audit = blend(first, secondary, image, primary['frame'], supported)
    item = {**second_roof, 'ring': list(secondary.exterior.coords)[:-1],
            'holes': [list(h.coords)[:-1] for h in secondary.interiors]}
    footprints = {method: first, 'registered_other': item, 'paired_eaves': fused}
    reference = polygon(primary['reference'])
    return {**result, 'status': audit['decision'], 'vote': audit, 'pixel_transform': matrix.tolist(),
            'predictions': footprints, 'scores': {k: outline_metrics(o, reference, primary['frame']) for k,o in footprints.items()},
            'features': [{'type': 'Feature', 'properties': {'method': k, 'case': primary['case_id'], 'reviewed': False},
                          'geometry': mapping(geographic(o, primary['frame']))} for k,o in footprints.items()]}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--primary', required=True, type=Path)
    cli.add_argument('--other', required=True, type=Path)
    cli.add_argument('--method', choices=('whole_image', 'supported_assembly', 'repeated_assembly'), default='whole_image')
    cli.add_argument('--out', required=True, type=Path)
    args = cli.parse_args()
    report = compare(json.loads(args.primary.read_text()), json.loads(args.other.read_text()), args.method)
    atomic_json(args.out, report)
    print(report['status'], {k: round(v['iou'], 3) for k, v in report.get('scores', {}).items()})
