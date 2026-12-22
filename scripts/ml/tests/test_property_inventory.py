import copy

import pytest
from scripts.ml.experiments.fieldwork_grounds import read_ground_features, relationships
from shapely.geometry import LineString, Point, box, mapping


def test_fence_measurements_on_shared_edge_and_offset_on_one_side():
    groups = [([{'pfi': 'A'}], box(0, 0, 10, 10)), ([{'pfi': 'B'}], box(10, 0, 20, 10))]
    shared = relationships(LineString([(10, 0), (10, 8)]), groups)
    assert [r['length_in_or_on_lot_m'] for r in shared] == [8, 8]
    inside, nearby = relationships(LineString([(9.8, 1), (9.8, 8)]), groups)
    assert inside['length_in_or_on_lot_m'] == 7
    assert nearby['length_in_or_on_lot_m'] == 0 and nearby['length_within_boundary_band_m'] == 7
    assert len(relationships(Point(10, 5), groups)) == 2
    assert len(relationships(Point(1, 2), groups)) == 1


def test_native_image_export_binds_drawing_to_frame_revision_and_label():
    scene = {'id': 'scene-a', 'image_width': 100, 'image_height': 100, 'image_sha256': 'a'*64,
             'centroid': {'lon': 145., 'lat': -37.}, 'pixel_to_meters': [[.1, 0], [0, -.1], [0, 5.]]}
    groups = [{'lots': [{'pfi': 'A'}], 'polygon': box(0, 0, 50, 100)},
              {'lots': [{'pfi': 'B'}], 'polygon': box(50, 0, 100, 100)}]
    labels = [{'id': s, 'name': n, 'projectId': 'p'} for s, n in [('g', 'Garden bed'), ('f', 'Fence line'), ('t', 'Tree trunk')]]
    bed = box(.2, .2, .8, .8).difference(box(.3, .3, .4, .4))
    marks = [{'id': s, 'labelId': s, 'geometry': mapping(g)} for s, g in [
        ('g', bed), ('f', LineString([(.5, .2), (.5, .8)])), ('t', Point(.4, .3))]]
    source = {'url': '/api/v1/assets/'+scene['image_sha256'], 'width': 100, 'height': 100}
    item = {'id': 'i', 'projectId': 'p', 'revision': 3, 'adapter': 'image', 'source': source,
            'annotations': marks, 'status': 'in_review', 'crop': {'x': .2, 'y': .2, 'width': .6, 'height': .6}}
    export = {'schemaVersion': 1, 'project': {'id': 'p'}, 'cursor': '23', 'items': [item], 'labels': labels}
    features, matched = read_ground_features(export, scene, groups, {'A'})
    assert matched == 1 and len(features) == 3
    garden, fence, trunk = [f['properties'] for f in features]
    assert garden['observed_area_m2'] == 35
    assert [p['area_m2'] for p in garden['parcel_measurements']] == [17, 18]
    assert fence['revision'] == 3 and fence['item_status'] == 'in_review' and fence['observed_length_m'] == 6
    assert trunk['parcel_measurements'][0]['parcels'] == [{'pfi': 'A'}]
    assert not read_ground_features(export, scene, groups, {'C'})[0]
    for changes in [{'url': 'https://different.example'+source['url']}, {'url': '/api/v1/assets/'+'b'*64}, {'sceneId': 'scene-b'}]:
        different = copy.deepcopy(export)
        different['items'][0]['source'].update(changes)
        assert read_ground_features(different, scene, groups, {'A'}) == ([], 0)
    bad = copy.deepcopy(export)
    bad['items'][0]['source']['width'] = 200
    with pytest.raises(ValueError, match='dimensions'):
        read_ground_features(bad, scene, groups, {'A'})
    bad = copy.deepcopy(export)
    bad['items'][0]['annotations'][2]['geometry'] = mapping(Point(1.1, .5))
    with pytest.raises(ValueError, match='normalized'):
        read_ground_features(bad, scene, groups, {'A'})
