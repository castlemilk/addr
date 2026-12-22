"""Synthetic local geometry. No register, study file or network required."""

import itertools
import json
import sqlite3

import pytest
import shapely as shp
from scripts.ml import flood_study as flood
from scripts.ml import site_analysis as sites
from scripts.ml.street_frontage import LAT, LON, X, Y


def xy(x, y):
    return LON + x / X, LAT + y / Y


def box(x, y, u, v):
    return shp.box(*xy(x, y), *xy(u, v))


def record(fid=1):
    return {
        "OBJECTID": fid, "STUDY_FID": 123, "STUDY_NAME": "Sample drain",
        "MODELLING_SCENARIO": "Existing Condition", "FLOOD_EVENT": "1PCT",
        "FLOOD_TYPE": "Underground Drains", "STUDY_DATE": 86400000, "ACCEPTED_ON": None,
    }


def bundle():
    feature = {"properties": record(), "geometry": sites.geometry(box(0, 0, 10, 10))}
    return {"objectIds": [1]}, {"features": [{"attributes": record()}]}, {
        "type": "FeatureCollection", "features": [feature],
    }


def test_study_requires_matching_ids_fields_and_condition(tmp_path):
    ids, table, extent = bundle()
    reviewed = flood.Study(flood.checked_features(ids, table, extent))
    assert reviewed.sources[1]["date"] == "1970-01-02"
    assert reviewed.sources[1]["accepted"] is None
    for item in [ids, table, extent]:
        item["exceededTransferLimit"] = True
        with pytest.raises(ValueError, match="Incomplete"):
            list(flood.checked_features(ids, table, extent))
        del item["exceededTransferLimit"]
    for bad in [[], [1, 1], [1, 2], [2]]:
        with pytest.raises(ValueError, match="Incomplete"):
            list(flood.checked_features({"objectIds": bad}, table, extent))
    for key, value in [
        ("FLOOD_EVENT", "5PCT"), ("FLOOD_TYPE", "Other"),
        ("MODELLING_SCENARIO", "Future"), ("STUDY_NAME", "Changed"),
    ]:
        ids, table, extent = bundle()
        extent["features"][0]["properties"][key] = value
        if key != "STUDY_NAME":
            table["features"][0]["attributes"][key] = value
        with pytest.raises(ValueError, match="Unexpected"):
            list(flood.checked_features(ids, table, extent))
    for name in flood.PINS:
        (tmp_path / name).write_text("{}")
    with pytest.raises(ValueError, match="reviewed release"):
        flood.Study.load(tmp_path)


def test_positive_area_holes_repairs_and_coverage():
    lot = box(0, 0, 10, 10)
    sliver = box(0, 0, .0009, 10)
    edge = box(10, 0, 11, 10)
    study = flood.Study([(record(), edge), (record(2), sliver)])
    inside, refs = study.for_lot(lot)
    assert sites.area(inside) == 0 and refs == []
    assert study.for_lot(shp.box(144, -38, 145, -37)) == (None, [])
    invalid = shp.Polygon([xy(2, 2), xy(4, 4), xy(2, 4), xy(4, 2), xy(2, 2)])
    fixed = flood.Study([(record(), invalid)])
    shape, rows = fixed.for_lot(lot)
    assert rows[0]["repaired"] and shape.is_valid and sites.area(shape) == pytest.approx(2)
    usual = flood.Study([(record(), box(1, 1, 5, 5)), (record(3), edge), (record(2), box(4, 1, 7, 5))])
    shape, rows = usual.for_lot(lot.difference(box(2, 2, 4, 4)))
    assert sites.area(shape) == pytest.approx(20)
    assert [r["objectId"] for r in rows] == [1, 2]


def test_study_tiles_rejoin_before_measuring():
    # Many vertices across several subdivisions and a hole.
    g = shp.buffer(shp.Point(LON, LAT), .004, quad_segs=260).difference(box(-5, -5, 5, 5))
    study = flood.Study([(record(), g)])
    assert len(study.ids) > 1
    inside, records = study.for_lot(box(-600, -600, 600, 600))
    assert len(records) == 1
    assert sites.area(inside.symmetric_difference(g)) < 1e-6


def test_union_of_controls_and_study_preserves_unknown():
    lot = box(0, 0, 10, 10)
    candidate = box(0, 0, 6, 10)
    control = {"geometry": sites.geometry(candidate), "code": "SBO", "ufi": 2, "name": "Example", "layer": "plan_overlay"}
    planning = {"controls": [control, control], "areaM2": 60}
    study = flood.Study([(record(), box(4, 0, 11, 10))])
    details, layers = sites.flood_evidence(lot, planning, study)
    assert details["commonM2"] == pytest.approx(20)
    assert sites.area(layers["either"]) == pytest.approx(100)
    assert sites.area(layers["planning"]) == pytest.approx(60)
    assert sites.area(layers["study"]) == pytest.approx(60)
    assert "either" not in sites.flood_evidence(lot, None, study)[1]
    assert "study" not in sites.flood_evidence(lot, planning, None)[1]
    assert sites.area(sites.flood_evidence(lot, {"controls": [], "areaM2": 0}, study)[1]["either"]) == pytest.approx(60)
    with pytest.raises(ValueError, match="Planning area"):
        sites.flood_evidence(lot, {**planning, "areaM2": 59}, study)


def test_adjustments_match_geometry_union_for_every_subset():
    polygons = {
        101: box(0, 0, 30, 30).difference(box(9, 9, 12, 12)),
        9: box(-2, 2, 34, 8), 92: box(7, 1, 21, 8),
        4: box(10, 2, 19, 7), 5: box(2, 2, 20, 12), 400: box(30, 12, 40, 20),
    }
    terms = list(sites.terms(polygons))
    assert all(sorted(ids) == ids and 400 not in ids for ids, _, _ in terms)
    assert any(len(ids) == 5 for ids, _, _ in terms)
    for n in range(1, len(polygons) + 1):
        for subset in itertools.combinations(polygons, n):
            selected = [polygons[k] for k in subset]
            independent = sites.area(shp.union_all(selected))
            active = [(v, g) for ids, v, g in terms if set(ids) <= set(subset)]
            computed = sum(sites.area(g) for g in selected) + sum(v for v, _ in active)
            assert computed == pytest.approx(independent, abs=1e-7)
            region = box(3, 1, 16, 5)
            inside = sum(sites.intersection(g, region) for g in selected)
            inside += sum(sites.intersection(g, region) * (1 if v > 0 else -1) for v, g in active)
            assert inside == pytest.approx(sites.intersection(shp.union_all(selected), region), abs=1e-7)
    with pytest.raises(ValueError, match="too deep"):
        list(sites.terms(dict.fromkeys(range(9), polygons[4])))


def test_only_supported_footprints_contribute():
    lot = box(0, 0, 10, 10)
    study = box(0, 0, 2, 10)
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
            CREATE TABLE intersection (surface INTEGER, footprint INTEGER, supported INTEGER);
            CREATE TABLE footprint (id TEXT, geometry TEXT);
            INSERT INTO intersection VALUES (1,1,0),(2,2,1),(2,3,1),(2,1,0);
        """)
        for i, obj in enumerate([box(-2, 0, 3, 10), box(4, 1, 7, 6), box(6, 1, 11, 6)], 1):
            db.execute("INSERT INTO footprint VALUES (?,?)", (i, shp.to_geojson(obj)))
        shapes, record = sites.building_evidence(db, 1, lot, study, "boundary_review")
        assert set(shapes) == {"candidate"} and record["candidateStudyM2"] == pytest.approx(20)
        assert sites.building_evidence(db, 1, lot, study, "shared_site") == ({}, {})
        assert sites.intersection(study, shapes.get("footprint")) is None
        shapes, record = sites.building_evidence(db, 2, lot, study, "matched")
        assert set(shapes) == {"footprint"} and record["footprintIds"] == ["2", "3"]
        assert sites.area(shapes["footprint"]) == pytest.approx(30)
        assert sites.intersection(study, shapes["footprint"]) == 0


def test_estimated_strip_with_trail_partial_edge_and_overlapping_paving():
    street = object.__new__(sites.StreetEvidence)
    street.reserves = {"2": box(0, 0, 9, 5)}
    street.trails = shp.STRtree([shp.LineString([xy(-1, 2), xy(13, 2)])])
    edge = {"name": "Example Road", "roadId": 3, "reserveIds": ["2"], "length": 10}
    band = {"outline": list(box(0, 0, 10, 5).exterior.coords), "pathOutline": list(box(0, 0, 10, 1).exterior.coords),
            "crossingOutlines": [list(box(0, 0, 2, 5).exterior.coords)], "support": .75, "area": 50, "width": 5}
    sides = [dict(edge, reading="estimated", strip=band), dict(edge, reading="unavailable", strip=None)]
    with sqlite3.connect(":memory:") as db:
        street.streets = db
        db.execute("CREATE TABLE street (key TEXT, details TEXT)")
        db.execute("INSERT INTO street VALUES ('lot',?)", (json.dumps(sides),))
        result, shapes = street.read("lot")
        assert len(result["frontages"]) == 2 and result["measuredSides"] == 1
        assert result["reservePercent"] == pytest.approx(90)
        assert result["trailM"] == pytest.approx(10)
        assert result["crossings"] == 1
        assert sites.area(shapes["paving"]) == pytest.approx(18)
        assert street.read("missing") == ({"frontages": [], "measuredSides": 0}, {})
