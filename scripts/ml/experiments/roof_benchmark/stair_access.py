"""Find a numbered shop door connected to the foot of a direction-tagged public-map stair."""

import argparse
import csv
import heapq
import json
import math
import sys
from collections import defaultdict
from xml.etree import ElementTree

from shapely.affinity import affine_transform
from shapely.geometry import LineString, Point, Polygon, shape


def local_metres(origin):
    """East/north tangent coordinates for neighbourhood distances on WGS84."""
    lon, lat = origin
    phi = math.radians(lat)
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    d = 1 - e2 * math.sin(phi) ** 2
    east = math.pi / 180 * a * math.cos(phi) / math.sqrt(d)
    north = math.pi / 180 * a * (1 - e2) / d ** 1.5
    return lambda geom: affine_transform(geom, [east, 0, 0, north, -east * lon, -north * lat])


def _walk_from(start, graph, limit):
    distances, previous, queue = {start: 0.0}, {}, [(0.0, start)]
    while queue:
        distance, node = heapq.heappop(queue)
        if distance != distances[node]:
            continue
        for other, way, length in graph[node]:
            next_distance = distance + length
            if next_distance <= limit and next_distance < distances.get(other, math.inf):
                distances[other] = next_distance
                previous[other] = node, way
                heapq.heappush(queue, (next_distance, other))
    return distances, previous


def _descent(tags, nodes):
    incline = tags.get('incline', '').strip().lower()
    foot_direction = tags.get('oneway:foot')
    if incline == 'down' and foot_direction != '-1':
        return nodes
    if incline == 'up' and foot_direction not in ('yes', '1', 'true'):
        return nodes[::-1]
    return []


def locate(osm, lot, *, unit, house, street, max_walk=15.0):
    """Return every qualifying entrance/flight. Distances follow shared node IDs, including intermediate corners.

    The returned routes are cartographic evidence of access. Callers must check physical evidence and source
    lineage before assigning a level. Two possible approaches or entrances are left explicit.
    """
    if lot.is_empty or not lot.is_valid or lot.geom_type not in ('Polygon', 'MultiPolygon'):
        raise ValueError('A valid registered ground polygon is required')
    if not math.isfinite(max_walk) or max_walk <= 0:
        raise ValueError('The walk search distance must be positive')
    metric = local_metres(lot.representative_point().coords[0])
    ground = metric(lot)
    xml = osm if isinstance(osm, ElementTree.ElementTree) else ElementTree.parse(osm)
    nodes = {n.get('id'): (float(n.get('lon')), float(n.get('lat'))) for n in xml.findall('node')}
    tags = lambda e: {tag.get('k'): tag.get('v') for tag in e.findall('tag')}
    marked_doors = {n.get('id') for n in xml.findall('node') if tags(n).get('entrance') not in (None, 'no', 'exit', 'emergency')}
    graph, stairs, shops = defaultdict(list), [], []
    for way in xml.findall('way'):
        data, wid = tags(way), way.get('id')
        refs = [n.get('ref') for n in way.findall('nd')]
        if len(refs) < 2 or any(ref not in nodes for ref in refs):
            continue
        if (data.get('addr:unit', '').casefold() == str(unit).casefold()
                and data.get('addr:housenumber', '').casefold() == str(house).casefold()
                and data.get('addr:street', '').casefold() == street.casefold() and data.get('indoor') == 'room'
                and len(refs) >= 4 and refs[0] == refs[-1]):
            room = Polygon([nodes[r] for r in refs])
            if room.is_valid and ground.intersection(metric(room)).area > 0:
                shops.append((wid, room, sorted(marked_doors.intersection(refs))))
        if data.get('foot', data.get('access')) in ('private', 'no') or data.get('area') == 'yes':
            continue
        if data.get('highway') == 'steps':
            ordered = _descent(data, refs)
            if ordered:
                stairs.append((wid, ordered))
        if data.get('highway') not in ('footway', 'pedestrian', 'path', 'corridor') or refs[0] == refs[-1]:
            continue
        for a, b in zip(refs, refs[1:]):
            length = metric(LineString([nodes[a], nodes[b]])).length
            # Search upstream from the door so the returned landing-to-door route respects signed directions.
            if data.get('oneway:foot') != '-1':
                graph[b].append((a, wid, length))
            if data.get('oneway:foot') not in ('yes', '1', 'true'):
                graph[a].append((b, wid, length))
    matches = []
    for room_id, room, doors in shops:
        for door in doors:
            distances, previous = _walk_from(door, graph, max_walk)
            for stair_id, ordered in stairs:
                upper, lower = ordered[0], ordered[-1]
                if lower not in distances or not graph[upper]:
                    continue
                path, ways = [lower], []
                while path[-1] != door:
                    parent, way = previous[path[-1]]
                    path.append(parent)
                    ways.append(way)
                drawn_stair = LineString([nodes[n] for n in ordered])
                matches.append({
                    'roomId': room_id, 'roomGeometry': room, 'entranceId': door, 'entrance': Point(nodes[door]),
                    'stairsId': stair_id, 'stairs': drawn_stair, 'stairRunM': metric(drawn_stair).length,
                    'topId': upper, 'top': Point(nodes[upper]), 'bottomId': lower, 'bottom': Point(nodes[lower]),
                    'approachNodeIds': path, 'approachWayIds': list(dict.fromkeys(ways)),
                    'approach': LineString([nodes[n] for n in path]) if len(path) > 1 else Point(nodes[door]),
                    'doorWalkM': distances[lower], 'alternativeUpperWalkM': distances.get(upper),
                    'upperWayIds': sorted({w for _, w, _ in graph[upper]}),
                })
    return {'roomIds': [s[0] for s in shops], 'entranceIds': sorted({d for _, _, ds in shops for d in ds}),
            'matches': matches}


def compare_site(osm, parcels, addresses, *, house, street, locality, max_walk=15.0):
    """Compare lot-number and official-address matching on active units within a site's plan.

    Each row keeps ambiguous or missing evidence visible. Only one containing parcel permits a room lookup.
    """
    from scripts.ml.mooroolbark_register import official_key

    xml = osm if isinstance(osm, ElementTree.ElementTree) else ElementTree.parse(osm)
    rows = []
    for feature in sorted(addresses, key=lambda f: (f['properties'].get('blg_unit_id_1') or 0, f['properties']['OBJECTID'])):
        props = feature['properties']
        if (props.get('property_status') != 'A' or props.get('is_primary') != 'Y'
                or (props.get('locality_name') or '').casefold() != locality.casefold()):
            continue
        _, street_key, house_key, unit_key = official_key(props)
        if not unit_key or (street_key.casefold(), house_key.casefold()) != (street.casefold(), house.casefold()):
            continue
        unit = unit_key.split(' ', 1)[1]
        point = shape(feature['geometry']) if feature.get('geometry') else None
        containing = [(lot, geom) for lot, geom in parcels if lot != 'CM' and point is not None and geom.covers(point)]
        row = {'vicmap_address_id': props['OBJECTID'], 'unit': unit,
               'lot_numbers_at_point': '|'.join(sorted(lot for lot, _ in containing)),
               'parcel_count': len(containing), 'lot_number_room_ids': '', 'street_unit_room_ids': '',
               'marked_door_ids': '', 'lower_landing_stair_ids': ''}
        if len(containing) == 1:
            lot, geom = containing[0]
            options = dict(house=house, street=street, max_walk=max_walk)
            actual = locate(xml, geom, unit=unit, **options)
            naive = actual if unit == lot else locate(xml, geom, unit=lot, **options)
            row.update(lot_number_room_ids='|'.join(naive['roomIds']), street_unit_room_ids='|'.join(actual['roomIds']),
                       marked_door_ids='|'.join(actual['entranceIds']),
                       lower_landing_stair_ids='|'.join(sorted({match['stairsId'] for match in actual['matches']})))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('osm', 'parcels', 'plan', 'house', 'street'):
        parser.add_argument('--' + key, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--unit', help='Official street unit for a single stair and door search')
    mode.add_argument('--site-addresses', help='Vicmap Address GeoJSON for a site-wide comparison in CSV')
    parser.add_argument('--lot', help='Registered lot number for a single unit')
    parser.add_argument('--locality', help='Suburb for the site-wide comparison')
    parser.add_argument('--max-walk', type=float, default=15.0)
    args = parser.parse_args()
    with open(args.parcels) as handle:
        parcels = [(str(f['properties']['parcel_lot_number']), shape(f['geometry'])) for f in json.load(handle)['features']
                   if f['properties'].get('parcel_plan_number') == args.plan
                   and f['properties'].get('parcel_status') == f['properties'].get('parv_status') == 'A']
    if not parcels:
        parser.error('No active parcels match the requested plan')
    if args.site_addresses:
        if not args.locality or args.lot is not None:
            parser.error('Use --locality with a site address extract')
        with open(args.site_addresses) as handle:
            rows = compare_site(args.osm, parcels, json.load(handle)['features'],
                                house=args.house, street=args.street, locality=args.locality, max_walk=args.max_walk)
        if not rows:
            parser.error('No active primary unit addresses match the requested site')
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        return
    lots = [geom for lot, geom in parcels if lot == args.lot]
    if len(lots) != 1:
        parser.error('Expected a single active cadastral parcel for the specified lot and plan')
    result = locate(args.osm, lots[0], unit=args.unit, house=args.house, street=args.street, max_walk=args.max_walk)
    print(json.dumps(result, default=lambda geom: geom.__geo_interface__, indent=2))


if __name__ == '__main__':
    main()
