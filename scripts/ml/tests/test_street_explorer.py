"""Offline geometry, image abstention, coverage arithmetic and source binding."""

import json
import sqlite3
from contextlib import closing

import numpy as np
import pytest
from scripts.ml import explore_index as idx
from scripts.ml import vicmap_streets as feed
from scripts.ml.street_frontage import Frontage, Streets, to_geo
from scripts.ml.street_index import generation, readonly, segment_details
from scripts.ml.street_surface import STEP, measure
from shapely import to_geojson
from shapely.geometry import Polygon, box


def reserve(points, pfi=1):
    return {
        "properties": {"pfi": pfi, "intersection": "N", "z_level": "G"},
        "geometry": {"type": "Polygon", "coordinates": [to_geo(points)]},
    }


def road(line, pfi=2, **overrides):
    return {
        "properties": {
            "road_status": "O",
            "feature_type_code": "road",
            "road_seal": "1",
            "vehicular_access": "1",
            "div_rd": "U",
            "class_code": "5",
            "ezi_road_name": "SAMPLE ROAD",
            "pfi": pfi,
            **overrides,
        },
        "geometry": {"type": "LineString", "coordinates": to_geo(line)},
    }


def network(lines=None, south=None):
    return Streets(
        {
            "road_casement_polygon": [reserve((south or box(-8, -20, 30, 0)).exterior.coords)],
            "tr_road": lines or [road([[-8, -8], [30, -8]])],
        }
    )


def test_frontage_needs_a_real_reserve_and_an_open_named_road():
    lot = box(0, 0, 20, 35)
    (edge,) = network().find(lot)
    assert edge.length == pytest.approx(20)
    assert edge.distance == pytest.approx(8, abs=0.01) and edge.name == "SAMPLE ROAD"
    assert Polygon(edge.band(0, edge.distance)).intersection(lot).area == 0
    assert not network(south=box(-8, -20, 30, -1)).find(lot)
    for field, value in [
        ("road_status", "C"),
        ("div_rd", "DD"),
        ("vehicular_access", "0"),
        ("ezi_road_name", "UNNAMED"),
        ("feature_type_code", "trail"),
    ]:
        assert not network([road([[-8, -8], [30, -8]], **{field: value})]).find(lot)
    assert not network([road([[-4, -8], [3, -8]])]).find(lot)
    assert not network([road([[10, -18], [10, 3]])]).find(lot)


def test_a_corner_can_have_two_independent_sides():
    layers = {
        "road_casement_polygon": [
            reserve(box(-10, -15, 30, 0).exterior.coords),
            reserve(box(20, 0, 40, 40).exterior.coords, 2),
        ],
        "tr_road": [
            road([[-9, -8], [35, -8]]),
            road([[28, -10], [28, 42]], 4, ezi_road_name="EAST ST"),
            road([[-9, -2], [20, -2]], 5, feature_type_code="trail"),
        ],
    }
    edges = Streets(layers).find(box(0, 0, 20, 35))
    assert {edge.name for edge in edges} == {"SAMPLE ROAD", "EAST ST"}
    assert edges[1].trail == pytest.approx(2, abs=0.01)
    assert not edges[0].trail
    assert Polygon(edges[0].band(0, 5)).intersection(Polygon(edges[1].band(0, 5))).area == 0
    assert Frontage.restore(edges[0].data()).data() == edges[0].data()


def photo(edge):
    u, v = np.arange(-5, edge.length + 5, STEP), np.arange(-1, edge.distance + 3, STEP)
    rgb = np.full((len(v), len(u), 3), [72, 142, 62], dtype=np.float32)
    rgb[(v >= 0.5) & (v < 2)] = [186, 186, 187]
    rgb[:, (u >= 6) & (u < 9)] = [178, 178, 179]
    rgb[v >= 4.5] = [97, 97, 103]
    rgb[(v >= 4.25) & (v < 4.5)] = [181, 182, 180]
    return u, v, rgb


def test_paving_and_crossing_intersect_once_and_overlay_is_aggregated():
    lot = box(0, 0, 20, 35)
    (edge,) = network().find(lot)
    result = segment_details(edge, lot, type("Photo", (), {"sample": staticmethod(photo)})())
    strip = result["strip"]
    assert strip["width"] == pytest.approx(4.5, abs=0.5)
    assert len(strip["crossings"]) == 1 and strip["path"]
    assert strip["crossingArea"] == pytest.approx(3 * (strip["width"] - 1.5), abs=0.1)
    assert strip["area"] == pytest.approx(
        strip["remaining"] + strip["pathArea"] + strip["crossingArea"], abs=0.02
    )
    assert strip["green"] + strip["dark"] <= strip["remaining"] + 0.01
    grid = strip["grid"]
    assert grid["columns"] == 20 and len(grid["green"]) == grid["rows"] * grid["columns"]
    assert set(grid) == {"green", "dark", "columns", "rows"} and set(grid["dark"]) == {"0"}


def test_no_photo_or_disagreement_never_supplies_a_width():
    lot = box(0, 0, 20, 35)
    (edge,) = network().find(lot)
    assert segment_details(edge, lot, None)["reading"] == "unavailable"
    assert measure(edge, None) is None
    u, v, rgb = photo(edge)
    assert measure(edge, (u, v, np.full_like(rgb, 90))) is None
    assert measure(edge, (u, v, np.zeros_like(rgb))) is None
    split = np.full_like(rgb, [72, 142, 62])
    split[(v[:, None] >= np.where(u < 10, 3, 6))] = [97, 97, 103]
    assert measure(edge, (u, v, split)) is None
    edge.drift = 0.2
    assert measure(edge, (u, v, rgb)) is None


def test_an_intervening_lane_vetoes_a_distant_road_edge_but_a_path_does_not():
    (edge,) = network().find(box(0, 0, 20, 35))
    edge.arterial = True
    edge.distance = 30
    along, across, rgb = photo(edge)
    rgb[:] = [79, 151, 59]
    rgb[(across >= 2) & (across < 3.75)] = [102, 103, 108]
    rgb[across >= 26.5] = [97, 97, 103]
    sample = along, across, rgb
    assert measure(edge, sample)["width"] == pytest.approx(26.5, abs=0.5)
    rgb[(across >= 5) & (across < 10)] = [97, 97, 103]
    assert measure(edge, sample) is None


def test_only_complete_independently_matched_roofs_are_compared():
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE aerial(id,geometry,complete)")
        db.execute("CREATE TABLE coverage(pfi,government_property,aerial_id,address_result)")
        geo = to_geojson(box(145.31, -37.78, 145.3101, -37.7799))
        db.executemany("INSERT INTO aerial VALUES(?,?,?)", [(1, geo, 1), (2, geo, 0)])
        db.executemany(
            "INSERT INTO coverage VALUES(?,?,?,?)",
            [
                (11, "p1", 1, "both_sources"),
                (12, "p2", 1, "aerial_only"),
                (13, "p3", 2, "both_sources"),
                (14, "p4", 1, "both_sources"),
            ],
        )
        assert idx.aerial_areas(db, {(14, "p4")}) == {11: pytest.approx(98, abs=0.2)}


def test_canopy_cover_clips_overhangs_and_excludes_holes_and_duplicates():
    lot = box(0, 0, 10, 10).difference(box(4, 4, 6, 6))
    masks = [(to_geojson(g),) for g in (box(-4, 0, 5, 10), box(0, 0, 5, 10), box(4, 4, 6, 6))]
    assert idx.percent_cover(lot, masks) == 50
    assert idx.percent_cover(lot, []) == 0


def test_survey_centres_count_once_and_zero_is_not_missing():
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE tree(ufi TEXT,lon,lat,radius,height)")
        db.executemany(
            "INSERT INTO tree VALUES(?,?,?,?,?)",
            [("a", 145.31, -37.78, 3, 12), ("b", 145.32, -37.78, 2, None)],
        )
        survey = idx.TreeSurvey(db)
    region = box(145.305, -37.79, 145.315, -37.77)
    assert [point["ufi"] for point in survey.inside(region)] == ["a"]
    assert survey.inside(box(145.305, -37.79, 145.306, -37.77)) == []
    assert survey.inside(box(10, 1, 11, 2)) is None
    assert idx.street_values([{"length": 8, "strip": None}], survey) == ({"frontage": 8}, None)


def test_generation_is_atomic_and_published_read_only(tmp_path):
    file = tmp_path / "index.sqlite"
    with generation(file) as db:
        db.execute("INSERT INTO metadata VALUES ('name','first')")
    with pytest.raises(ValueError), generation(file) as db:
        db.execute("INSERT INTO metadata VALUES ('name','second')")
        raise ValueError("interrupted")
    with readonly(file) as db:
        assert db.execute("SELECT value FROM metadata").fetchall() == [("first",)]
        with pytest.raises(sqlite3.OperationalError):
            db.execute("DELETE FROM metadata")


def test_source_snapshot_rejects_truncation_and_mutation(tmp_path):
    original = tmp_path / "input"
    original.mkdir()
    root = tmp_path / "output"
    for layer, feature in [
        ("tr_road", road([[0, 0], [10, 1]])),
        ("road_casement_polygon", reserve(box(0, 0, 1, 1).exterior.coords)),
    ]:
        fc = {
            "type": "FeatureCollection",
            "timeStamp": "2026-01-01",
            "features": [feature],
            "numberReturned": 1,
            "numberMatched": 1,
            "crs": {"properties": {"name": "urn:ogc:def:crs:EPSG::4326"}},
        }
        with pytest.raises(ValueError):
            feed.check(layer, json.dumps({**fc, "numberMatched": 2}).encode())
        (original / (layer + ".json")).write_text(json.dumps(fc))
    feed.fetch(root, original)
    folder = root / (root / "current").read_text()
    assert len(feed.read(folder)[0]["tr_road"]) == 1
    with (folder / "tr_road.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="source changed"):
        feed.read(folder)
