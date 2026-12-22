"""Estimate a mapped shop footprint and test a return beneath its adjacent upper walkway."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from shapely.geometry import LineString, Point, Polygon, mapping, shape
from shapely.ops import unary_union

from scripts.ml.experiments.roof_benchmark.stair_access import local_metres


def heading(a, b):
    return math.atan2(b[1] - a[1], b[0] - a[0])


def angle_difference(a, b):
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def landing_leg(walk, top, metric, max_turn=20):
    """Follow the last straight leg up to its first bend. Intermediate collinear map nodes do not truncate it."""
    coords = list(walk.coords)
    if coords[0] == top.coords[0]:
        coords.reverse()
    if coords[-1] != top.coords[0]:
        raise ValueError('Upper landing must be a mapped endpoint of the upper walkway')
    points = list(metric(LineString(coords)).coords)
    if any(a == b for a, b in zip(points, points[1:])):
        raise ValueError('Consecutive identical path nodes cannot establish a bearing')
    last = heading(points[-2], points[-1])
    start = len(coords) - 2
    while start and angle_difference(heading(points[start - 1], points[start]), last) < math.radians(max_turn):
        start -= 1
    if start == 0:
        raise ValueError('The path has no mapped bend to bound this scenario')
    return LineString(coords[start:])


def strip_to_centreline(footprint, leg, metric):
    """Project the ends of the upper leg orthogonally onto a single facing wall in the local metric frame."""
    outline = list(footprint.exterior.coords)
    sides = [LineString([a, b]) for a, b in zip(outline, outline[1:]) if a != b]
    walls = [metric(side) for side in sides]
    path = metric(leg)
    start, end = Point(path.coords[0]), Point(path.coords[-1])
    which = [min(range(len(walls)), key=lambda i: walls[i].distance(point)) for point in (start, end)]
    if which[0] != which[1]:
        raise ValueError('The walkway endpoints face different wall segments')
    i = which[0]
    wall = walls[i]
    fractions = [wall.project(point, normalized=True) for point in (start, end)]
    if any(t <= 0 or t >= 1 for t in fractions):
        raise ValueError('A projection ends at a corner, so the facing wall is ambiguous')
    difference = angle_difference(heading(start.coords[0], end.coords[0]), heading(*wall.coords))
    if min(difference, math.pi - difference) > math.radians(20):
        raise ValueError('The upper path does not run alongside this wall')
    first, last = [sides[i].interpolate(t, normalized=True).coords[0] for t in fractions]
    band = Polygon([*leg.coords, last, first])
    if not band.is_valid or metric(band).area <= 0 or metric(band.intersection(footprint)).area > 1e-6:
        raise ValueError('The proposed test strip must sit outside the mapped shop')
    return band, [point.distance(wall) for point in (start, end)]


def estimate(source):
    features = {f['id']: f for f in source['features']}
    g = {key: shape(f['geometry']) for key, f in features.items()}
    room, door = g['mapped-room'], g['shop-door']
    metric = local_metres(door.coords[0])
    if room.geom_type != 'Polygon' or not room.is_valid or not room.boundary.covers(door):
        raise ValueError('The addressed room must have a valid outline containing its mapped door on the wall')
    if not g['descending-stairs'].boundary.covers(g['stair-top']):
        raise ValueError('The upper landing must join the mapped stair')
    leg = landing_leg(g['frontage-walk'], g['stair-top'], metric)
    primary_band, widths = strip_to_centreline(room, leg, metric)
    matches = [key for key, f in features.items() if f['properties'].get('lot') not in (None, 'CM')
               and g[key].covers(g['vicmap-address'])]
    if len(matches) != 1:
        raise ValueError('The registered unit address must fall in exactly one numbered lot')
    lot_key, = matches
    lot = g[lot_key]
    parcel_band, _ = strip_to_centreline(lot, leg, metric)
    if metric(primary_band.difference(g['mapped-canopy'])).area > 1e-6:
        raise ValueError('The stress-test strip extends beyond the mapped overhead cover')
    alternative = unary_union([room, primary_band])
    # The projection points lie on an interpolated source edge. Snap only the sub-millimetre
    # numerical seam if the geographic overlay regards that edge as disjoint.
    if alternative.geom_type == 'MultiPolygon':
        from shapely.ops import snap
        alternative = unary_union([snap(room, primary_band, 1e-12), primary_band])
    if alternative.geom_type != 'Polygon' or not alternative.is_valid:
        raise ValueError('The extension must share one edge with the main room')
    def area(geometry):
        return metric(geometry).area

    if abs(area(alternative) - area(room) - area(primary_band)) > 1e-4:
        raise ValueError('The extended footprint must equal the room plus the tested return')

    def feature(key, geometry, role, **fields):
        return {'type': 'Feature', 'id': key, 'properties': {'role': role, **fields}, 'geometry': mapping(geometry)}

    source_keys = ['mapped-room', 'shop-door', 'descending-stairs', 'frontage-walk', 'mapped-canopy', lot_key, 'lot-CM']
    sources = {k: features[k]['properties']['sourceUrl'] for k in source_keys}
    address = source['metadata']['registeredAddress']
    return {
        'type': 'FeatureCollection', 'name': address.split(',')[0] + ' lower-shop occupancy estimate',
        'metadata': {
            'address': address, 'addressPfi': features['vicmap-address']['properties']['addressPfi'],
            'lot': features[lot_key]['properties']['lot'], 'plan': features[lot_key]['properties']['plan'],
            'preferredFeature': 'lower-shop-estimate', 'confidence': 'Moderate for the mapped western wall. Low for the concealed return.',
            'sourceExtractDate': source['metadata']['dateMelbourne'],
            'basis': 'Dated exterior photographs and a numbered room, doorway and connected stair. The mapper used Vicmap and aerial imagery.',
            'scope': 'Estimated horizontal footprint of the lower premises. A level drawing or interior measurement could change the western wall.',
            'sourceUrls': sources, 'photographs': source['metadata']['corroboration'], 'humanVerified': False, 'trainingEligible': False,
            'legalVerticalBoundary': None, 'sourcesCredit': '© OpenStreetMap contributors (ODbL 1.0). Vicmap © State of Victoria (CC BY 4.0).',
            'sensitivity': {'roomWallBandM2': area(primary_band), 'parcelWallBandM2': area(parcel_band),
                            'commonGroundOverlapM2': area(primary_band.intersection(g['lot-CM'])),
                            'parcelGroundAreaM2': area(lot), 'parcelOnlyM2': area(lot.difference(room)),
                            'roomRoofCanopyOverlapM2': area(room.intersection(g['mapped-canopy']))},
        },
        'features': [
            feature('lower-shop-estimate', room, 'preferred lower-storey footprint', areaM2=area(room),
                    addedUnderWalkwayM2=0.0, sourceUrl=sources['mapped-room']),
            feature('under-walkway-test-strip', primary_band, 'hypothetical return to the path centreline',
                    areaM2=area(primary_band), lengthAlongPathM=metric(leg).length, perpendicularGapsM=widths,
                    interpretation='A sensitivity case bounded by the mapped path bend and upper landing. The deck width and hidden wall are unknown.'),
            feature('extended-lower-shop', alternative, 'alternative lower-storey footprint', areaM2=area(alternative),
                    addedUnderWalkwayM2=area(primary_band)),
            feature('tested-upper-path', leg, 'mapped upper walkway from bend to landing', sourceUrl=sources['frontage-walk']),
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('access', type=Path, help='Unit 21 free-access GeoJSON')
    parser.add_argument('out', type=Path, help='Output estimate GeoJSON')
    args = parser.parse_args()
    raw = args.access.read_bytes()
    result = estimate(json.loads(raw))
    result['metadata']['sourceSha256'] = hashlib.sha256(raw).hexdigest()
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
