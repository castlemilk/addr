"""Provider areas describe jurisdictions around pins, independent of parcel links."""

import json

import pytest
import shapely
from scripts.ml.service_areas import DISTRIBUTORS, POWER, WATER, clip, index, metadata, snapshot
from shapely.geometry import Point, Polygon, box


def sample():
    return {
        "type": "FeatureCollection", "timeStamp": "2026-12-14T00:00:00Z",
        "numberMatched": 5, "numberReturned": 5,
        "crs": {"properties": {"name": "urn:ogc:def:crs:EPSG::4326"}},
        "features": [
            {"properties": {"pfi": i, "energy_distributor": name},
             "geometry": box(144, -38, 146, -37).__geo_interface__}
            for i, name in enumerate(DISTRIBUTORS, 1)
        ],
    }


def test_wfs_requires_complete_roles_identifiers_and_coordinates():
    response = sample()
    source, rows = snapshot(POWER, json.dumps(response).encode())
    assert len(rows) == 5 and len(source["sha256"]) == 64
    assert "licence" not in source
    assert "bbox" not in source["download"] and "address" not in source["download"]
    for field, value in (("numberMatched", 6), ("numberReturned", 1), ("crs", {})):
        with pytest.raises(ValueError, match="Incomplete"):
            snapshot(POWER, json.dumps({**response, field: value}).encode())
    response["features"][0]["properties"]["pfi"] = 2
    with pytest.raises(ValueError, match="Duplicate"):
        snapshot(POWER, json.dumps(response).encode())
    response = sample()
    response["features"][0]["properties"]["energy_distributor"] = "NEW"
    with pytest.raises(ValueError, match="Unknown"):
        snapshot(POWER, json.dumps(response).encode())


def test_duplicate_name_roles_remain_separate():
    rows = [metadata(WATER, {"watercorp_name": "Same", "watercorp_id": key, "watercorp_type_id": key,
                             "watercorp_type": role}) for key, role in
            ((1, "Urban Water Corporation"), (2, "Rural Water Corporation"))]
    assert rows[0]["role"] != rows[1]["role"] and rows[0]["id"] != rows[1]["id"]
    with pytest.raises(ValueError, match="role"):
        metadata(WATER, {"watercorp_name": "Water", "watercorp_type_id": 3, "watercorp_id": 21,
                         "watercorp_type": "Rural Water Corporation"})


def test_invalid_boundary_inside_window_cannot_be_silently_replaced():
    crossing = Polygon([(0, 0), (4, 4), (4, 0), (0, 4), (0, 0)])
    assert not crossing.is_valid
    with pytest.raises(ValueError, match="Invalid source"):
        clip(crossing, box(-1, -1, 5, 5))
    away = box(.1, 1.8, .3, 2.2)
    assert clip(crossing, away).equals(away)
    with pytest.raises(ValueError, match="polygon"):
        clip(Point(1, 1), away)


def test_windows_keep_neighbours_overlaps_and_holes():
    entire = box(144, -38, 146, -37)
    void = box(145.009, -37.996, 145.011, -37.994)
    partial = entire.difference(void)
    rows = [({"layer": POWER}, partial), ({"layer": WATER}, entire), ({"layer": POWER}, void)]
    data = index(rows, (14500, -3800, 14502, -3799))
    assert len(data["cells"]) == 2
    for cell in data["cells"]:
        west, south, east, north = cell["bounds"]
        assert west < 145.01 < east and south < -37.995 < north
        assert len(cell["areas"]) == 3
        for i, paths in cell["areas"]:
            actual = shapely.MultiPolygon([(p[0], p[1:]) for p in paths])
            assert actual.equals(rows[i][1].intersection(box(*cell["bounds"])))
            assert actual.covers(Point(145.01, -37.995)) == (i != 0)
    with pytest.raises(ValueError, match="coverage"):
        index(rows[:1], (14500, -3800, 14502, -3799))
