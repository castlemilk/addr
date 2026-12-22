from types import SimpleNamespace

import pytest
from scripts.ml.mooroolbark_cover import shared_cover
from scripts.ml.mooroolbark_register import choose_official, official_key
from scripts.ml.mooroolbark_support import (
    Roof,
    assess_roof,
    commercial_row,
    frame_coverage,
    groups,
    matched_buildings,
    roof_graph,
    shared_units,
)
from scripts.ml.mooroolbark_zones import classify
from scripts.ml.scene_confidence import geographic
from shapely.geometry import Point, box


def test_official_address_retains_unit_and_number_ranges():
    p = dict(
        state="VIC",
        postcode=3138,
        locality_name="MOOROOLBARK",
        road_name="SAMPLE",
        road_type="ROAD",
        road_suffix="EAST",
        house_number_1=1,
        house_suffix_1="A",
        house_number_2=9,
        blg_unit_id_1=2,
        blg_unit_prefix_1="G",
        blg_unit_id_2=3,
        blg_unit_type="SHOP",
    )
    key, street, number, unit = official_key(p)
    assert (street, number, unit) == ("SAMPLE ROAD EAST", "1A-9", "SHOP G2-3")
    assert key == ("VIC", "3138", "MOOROOLBARK", street, number, unit)


def test_duplicate_name_requires_unique_property_and_proposed_pin_never_wins_over_active():
    point = Point(145, -37)
    props = SimpleNamespace(
        surface_of={"A": 0, "B": 1},
        shapes=[box(144.99, -37.01, 145.01, -36.99), box(145.1, -37.01, 145.2, -36.99)],
    )
    a, b = (1, "A", point, True), (2, "B", point, True)
    assert choose_official([a, b], point, props) == (1, "name_and_property")
    assert choose_official([a, (3, "A", point, True)], point, props) == (None, "ambiguous_name")
    assert choose_official([(3, "B", point, False)], point, props) == (3, "proposed_name_and_pin")
    assert choose_official([a, (3, "B", point, False)], point, props) == (1, "name_and_property")
    assert choose_official([(2, "B", Point(145.2, -37), True)], point, props)[0] is None


def test_shared_roof_needs_joint_coverage_of_distinct_units_at_one_premise():
    left, right = box(0, 0, 4, 10), box(4, 0, 10, 10)
    props = SimpleNamespace(
        titles={0: ["A"], 1: ["B"], 2: ["C"]},
        vertical=set(),
        names={"A": {("STREET", "2", "UNIT 1")}, "B": {("STREET", "2", "UNIT 2")}, "C": set()},
        shapes=[left, right, box(2, 2, 8, 8)],
        enclosing_context=lambda *_: False,
    )
    outline = box(0, 0, 10, 10)
    hits = [(0, 0.4, False), (1, 0.6, False)]
    assert shared_units(props, outline, hits) == [(0, 0.4), (1, 0.6)]
    assert not shared_units(props, outline, [*hits, (2, 0.36, False)])
    props.shapes[1] = box(2, 0, 10, 10)
    assert not shared_units(props, outline, hits)
    props.shapes[1] = right
    props.names["B"] = {("STREET", "4", "UNIT 2")}
    assert not shared_units(props, outline, hits)
    props.names["B"] = {("STREET", "2", "UNIT 2")}
    props.vertical.add("B")
    assert not shared_units(props, outline, hits)


def test_actual_union_coverage_and_best_single_frame_are_separate():
    lot = box(0, 0, 10, 10)
    first = ("left", box(0, 0, 6, 10), 0.1)
    assert frame_coverage(lot, [first, ("right", box(6, 0, 10, 10), 0.1)]) == (1, 0.6, "left")
    assert frame_coverage(lot, [first, ("right", box(7, 0, 10, 10), 0.1)]) == (0.9, 0.6, "left")
    assert frame_coverage(lot, [first, ("overlap", box(1, 0, 5, 10), 0.05)]) == (0.6, 0.6, "left")
    assert frame_coverage(lot, []) == (0, 0, None)


def roof(name, g, scene="frame", resolution=0.1):
    return Roof(name, scene, g, resolution, 0.9, True)


def test_two_sources_corroborate_main_building_and_keep_outbuildings_as_site_evidence():
    main = box(0, 0, 10, 10)
    mapped = [(("m", main), 1, True)]
    a = (roof("a", main), 1, True)
    for ancillary in (box(12, 0, 15, 3), box(9.98, 0, 13, 3)):
        assert assess_roof(mapped, [a, (roof("shed", ancillary), 1, True)], False, True) == (
            "both_sources",
            "m",
            "a",
            1,
        )
    for competitor in (box(12, 0, 18, 6), box(8, 0, 12, 4)):
        assert (
            assess_roof(mapped, [a, (roof("other", competitor), 1, True)], False, True)[0]
            == "several"
        )
    assert assess_roof(mapped, [a], True, True)[0] == "site_only"
    assert assess_roof(mapped, [a], False, False)[0] == "incomplete"
    assert (
        assess_roof(mapped, [a, (roof("b", main, "sharper", 0.06), 1, True)], False, True)[2] == "b"
    )


def test_clustering_respects_same_image_and_prevents_transitive_joins():
    same = box(0, 0, 10, 10)
    assert len(groups([roof("0", same), roof("1", same)])) == 2
    rows = [roof(str(i), box(2 * i, 0, 10 + 2 * i, 10), str(i)) for i in range(3)]
    assert sorted(map(len, groups(rows))) == [1, 2]


def test_roof_graph_accepts_split_vertex_ids_and_rejects_unsupported_internal_lines():
    scene = {"centroid": {"lon": 145, "lat": -37}, "pixel_to_meters": [[1, 0], [0, 1], [0, 0]]}
    polygon = geographic({"ring": [[0, 0], [10, 0], [10, 10], [0, 10]]}, scene)
    vertices = [[0, 0], [5, 0], [5, 10], [0, 10], [5, 0], [10, 0], [10, 10], [5, 10]]
    graph = {
        "vertices": vertices,
        "faces": [[0, 1, 2, 3], [4, 5, 6, 7]],
        "edges": [{"kind": "ridge", "a": 1, "b": 2}],
    }
    assert len(roof_graph({"roof_annotation": graph}, scene, polygon)["faces"]) == 2
    for invalid in ([{"kind": "hip", "a": 0, "b": 1}], [{"kind": "valley", "a": 0, "b": 100}]):
        assert roof_graph({"roof_annotation": {**graph, "edges": invalid}}, scene, polygon) is None
    assert roof_graph({"roof_annotation": graph}, scene, box(0, 0, 1, 1)) is None


@pytest.mark.parametrize("key", ["vertices", "faces"])
def test_incomplete_graph_is_withheld(key):
    assert roof_graph({"roof_annotation": {key: []}}, {}, None) is None


def test_planning_context_requires_dominant_whole_property_coverage():
    lot = box(0, 0, 10, 10)
    parc = [("residential", "GRZ1", box(0, 0, 5, 10)), ("residential", "GRZ2", box(5, 0, 10, 10))]
    assert classify(lot, parc) == ("residential", 1, ["GRZ1", "GRZ2"])
    assert (
        classify(lot, [parc[0], ("commercial", "C1Z", box(5, 0, 10, 10))])[0] == "split_or_partial"
    )
    assert classify(lot, [parc[0], parc[0]])[0] == "split_or_partial"
    assert classify(lot, []) == ("uncovered", 0, [])


def test_commercial_row_requires_two_corroborating_roofs_and_separate_lots():
    building = box(0, 0, 20, 10)
    left, right = (1, box(0, 0, 9, 10)), (2, box(9, 0, 18, 10))
    assert commercial_row(building, building, [left, right]) == [(1, 0.45, 0.45), (2, 0.45, 0.45)]
    assert not commercial_row(building, building, [left, (2, box(1, 0, 10, 10))])
    assert not commercial_row(building, building, [left, (2, box(10, 0, 20, 25))])
    assert not commercial_row(building, box(10, 0, 21, 10), [left, right])


def test_school_inventory_keeps_two_distinct_source_pairs_and_rejects_ambiguous_pairs():
    a, b = box(0, 0, 10, 10), box(11, 0, 20, 10)
    mapped = [(("main", a), 1, True), (("hall", b), 1, True)]
    photos = [(roof("air-main", a), 1, True), (roof("air-hall", b), 1, True)]
    assert sorted(matched_buildings(mapped, photos)) == [
        ("hall", "air-hall", 1),
        ("main", "air-main", 1),
    ]
    assert list(matched_buildings([*mapped, (("duplicate", a), 1, True)], photos)) == [
        ("hall", "air-hall", 1)
    ]


def test_roof_coverage_is_clipped_to_one_lot_and_needs_agreement_within_it():
    lot = box(0, 0, 10, 10)
    roof = box(-40, 0, 3, 10)
    evidence = shared_cover(lot, [roof, roof], [box(-50, 0, 3, 10)], 1)
    assert evidence[0].equals(box(0, 0, 3, 10))
    assert evidence[1:] == (30, 0.3, 1)
    assert shared_cover(lot, [roof], [box(2, 0, 12, 10)], 1) is None
    assert shared_cover(lot, [roof], [box(4, 0, 14, 10)], 1) is None
    assert shared_cover(lot, [box(0, 0, 0.5, 10)], [box(0, 0, 0.5, 10)], 1) is None
    assert shared_cover(box(0, 0, 4, 3), [roof], [roof], 1) is None
