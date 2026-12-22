from io import StringIO
from xml.etree import ElementTree as ET

import pytest
from shapely.geometry import box

from scripts.ml.experiments.roof_benchmark.stair_access import compare_site, locate


def street(section='down', connected=True, oneway=None, stair_oneway=None, unit='21'):
    osm = ET.Element('osm')
    for name, (x, y) in {'door': (0, 0), 'a': (1, 0), 'b': (1, 1), 'c': (0, 1), 'junction': (-1, 0),
                          'foot': (-1, -1), 'copy': (-1, -1), 'top': (-1, -3), 'walk': (-3, -3)}.items():
        node = ET.SubElement(osm, 'node', id=name, lon=str(145 + x / 100000), lat=str(-38 + y / 100000))
        if name == 'door':
            ET.SubElement(node, 'tag', k='entrance', v='yes')

    def way(name, refs, tags):
        elem = ET.SubElement(osm, 'way', id=name)
        for ref in refs:
            ET.SubElement(elem, 'nd', ref=ref)
        for k, v in tags.items():
            if v is not None:
                ET.SubElement(elem, 'tag', k=k, v=v)

    way('unit', ['door', 'a', 'b', 'c', 'door'],
        {'indoor': 'room', 'addr:unit': unit, 'addr:housenumber': '66-74', 'addr:street': 'Brice Avenue'})
    way('lower-path', ['foot' if connected else 'copy', 'junction', 'door'], {'highway': 'footway', 'oneway:foot': oneway})
    way('flight', ['top', 'foot'], {'highway': 'steps', 'incline': section, 'oneway:foot': stair_oneway})
    way('upper-path', ['walk', 'top'], {'highway': 'footway'})
    return StringIO(ET.tostring(osm, encoding='unicode'))


def candidates(xml, unit='21'):
    return locate(xml, box(145, -38, 145.00001, -37.99999), unit=unit, house='66-74', street='Brice Avenue')['matches']


def test_inbound_footpath_follows_nodes_and_keeps_rise_unknown():
    match, = candidates(street(oneway='yes'))
    assert match['approachNodeIds'] == ['foot', 'junction', 'door']
    assert (match['topId'], match['bottomId']) == ('top', 'foot')
    assert match['upperWayIds'] == ['upper-path']
    assert 2.1 < match['stairRunM'] < 2.3
    assert match['doorWalkM'] > 1.9
    assert match['alternativeUpperWalkM'] is None


@pytest.mark.parametrize('opts', [{'connected': False}, {'section': None}, {'section': 'up'}, {'oneway': '-1'}, {'stair_oneway': '-1'}])
def test_proximity_is_insufficient_without_a_directed_connection(opts):
    assert candidates(street(**opts)) == []


def test_wrong_unit_stays_unmatched():
    assert candidates(street(), unit='22') == []


def test_official_range_on_differently_numbered_lot_and_ambiguous_shared_pin():
    address = {'properties': {'OBJECTID': 7, 'blg_unit_id_1': 9, 'blg_unit_id_2': 10,
                              'is_primary': 'Y', 'property_status': 'A',
                              'locality_name': 'MOOROOLBARK', 'state': 'VIC', 'postcode': '3138',
                              'road_name': 'BRICE', 'road_type': 'AVENUE', 'house_number_1': 66, 'house_number_2': 74},
               'geometry': {'type': 'Point', 'coordinates': [145.000005, -37.999995]}}
    lot = box(145, -38, 145.00001, -37.99999)
    site = dict(street='Brice Avenue', house='66-74', locality='Mooroolbark')
    row, = compare_site(street(unit='9-10'), [('9', lot)], [address], **site)
    assert row['unit'] == '9-10' and row['lot_number_room_ids'] == ''
    assert row['street_unit_room_ids'] == 'unit' and row['lower_landing_stair_ids'] == 'flight'
    ambiguous, = compare_site(street(unit='9-10'), [('9', lot), ('10', lot)], [address], **site)
    assert ambiguous['parcel_count'] == 2 and ambiguous['street_unit_room_ids'] == ''
    missing, = compare_site(street(unit='9-10'), [('9', lot)], [dict(address, geometry=None)], **site)
    assert missing['parcel_count'] == 0 and missing['street_unit_room_ids'] == ''
