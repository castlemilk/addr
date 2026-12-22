"""Read explicit ground-feature drawings from a native Fieldwork image-project export."""
from __future__ import annotations

from urllib.parse import urlsplit

from shapely.affinity import affine_transform, scale
from shapely.geometry import mapping, shape
from shapely.ops import transform

from ..scene_lot_tags import inverse_projection
from ..training.pull_artefacts import DEFAULT_REMOTE_URL

# Each native label has a distinct geometric meaning. Broad labels such as "vegetation" cannot establish a bed.
LABELS = {'garden bed': ('garden_bed', 'Polygon'), 'tree trunk': ('tree_trunk_location', 'Point'),
          'fence line': ('fence_line', 'LineString')}
FENCE_REVIEW_BAND_M = .5


def relationships(geometry, groups):
    """Measure ground geometry in metres. A line following a shared edge can have two adjacent parcels."""
    rows = []
    for parcels, lot in groups:
        if geometry.geom_type == 'Polygon':
            area = geometry.intersection(lot).area
            if area <= 0:
                continue
            measure = {'area_m2': round(area, 3), 'fraction': round(area / geometry.area, 4)}
        elif geometry.geom_type == 'LineString':
            length = geometry.intersection(lot).length
            near = geometry.intersection(lot.boundary.buffer(FENCE_REVIEW_BAND_M)).length
            if length <= 0 and near <= 0:
                continue
            measure = {'length_in_or_on_lot_m': round(length, 3), 'length_within_boundary_band_m': round(near, 3),
                       'boundary_review_band_m': FENCE_REVIEW_BAND_M}
        else:
            if not lot.covers(geometry):
                continue
            measure = {'point_in_or_on_lot': True, 'distance_to_boundary_m': round(geometry.distance(lot.boundary), 3)}
        rows.append({'parcels': parcels, **measure})
    return rows


def read_ground_features(export, scene, parcel_groups, subject_pfis):
    project = export['project']['id']
    if export.get('schemaVersion') != 1 or not isinstance(export.get('labels'), list) or not isinstance(export.get('items'), list):
        raise ValueError('Expected a native Fieldwork project export with items and labels')
    labels = {label['id']: LABELS[label['name'].strip().casefold()] for label in export['labels']
              if label.get('projectId') == project and label['name'].strip().casefold() in LABELS}
    (a, b), (d, e), (x, y) = scene['pixel_to_meters']
    matrix = [a, d, b, e, x, y]
    groups = [(g['lots'], affine_transform(g['polygon'], matrix)) for g in parcel_groups]
    origin = urlsplit(DEFAULT_REMOTE_URL)
    asset_path = '/api/v1/assets/' + scene['image_sha256']
    features, matching = [], 0
    for item in export['items']:
        source = item.get('source') or {}
        if item.get('projectId') != project or item.get('adapter') != 'image' or item.get('status') == 'rejected':
            continue
        url = urlsplit(source.get('url', ''))
        foreign_origin = (url.netloc or url.scheme) and (url.scheme, url.netloc) != (origin.scheme, origin.netloc)
        if url.path != asset_path or url.query or url.fragment or foreign_origin:
            continue
        if (source.get('width'), source.get('height')) != (scene['image_width'], scene['image_height']):
            raise ValueError('The Fieldwork image dimensions disagree with the registered scene')
        if source.get('sceneId', scene['id']) != scene['id']:
            continue
        matching += 1
        for mark in item.get('annotations', []):
            kind = labels.get(mark.get('labelId'))
            if not kind:
                continue
            raw = shape(mark['geometry'])
            if raw.geom_type != kind[1] or raw.is_empty or not raw.is_valid or raw.has_z or min(raw.bounds) < 0 or max(raw.bounds) > 1:
                raise ValueError(f'Invalid normalized {kind[1]} in {item["id"]}/{mark["id"]}')
            pixels = scale(raw, scene['image_width'], scene['image_height'], origin=(0, 0))
            metric = affine_transform(pixels, matrix)
            hits = relationships(metric, groups)
            if not any(p['pfi'] in subject_pfis for h in hits for p in h['parcels']):
                continue
            features.append({'type': 'Feature', 'id': f'{project}/{item["id"]}/{mark["id"]}',
                             'geometry': mapping(transform(inverse_projection(scene), pixels)),
                             'properties': {'role': 'fieldwork_drawing', 'kind': kind[0], 'origin': DEFAULT_REMOTE_URL,
                                            'project_id': project, 'item_id': item['id'], 'revision': item['revision'],
                                            'item_status': item.get('status'), 'annotation_id': mark['id'], 'label_id': mark['labelId'],
                                            'export_cursor': export.get('cursor'), 'image_sha256': scene['image_sha256'],
                                            'observed_length_m': round(metric.length, 3) if kind[1] == 'LineString' else None,
                                            'observed_area_m2': round(metric.area, 3) if kind[1] == 'Polygon' else None,
                                            'parcel_measurements': hits}})
    return features, matching
