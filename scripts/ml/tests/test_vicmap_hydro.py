"""Offline ingestion checks for public water features."""

import hashlib
import json

import pytest
from scripts.ml import vicmap_hydro as hydro

STAMP = "2026-12-14T00:00:00Z"
START = [145.31, -37.79]
END = [145.32, -37.78]
GEOMETRY = {
    "Point": START,
    "LineString": [START, END],
    "Polygon": [[START, [145.32, -37.79], END, START]],
}


def feature(layer, ufi=1):
    kind = hydro.LAYERS[layer]
    return {
        "type": "Feature", "id": layer + "." + str(ufi),
        "geometry": {"type": kind, "coordinates": GEOMETRY[kind]},
        "properties": {"ufi": ufi, "pfi": 14, "feature_quality_id": 0, "create_date_ufi": STAMP,
                       "feature_type_code": min(hydro.CODES[layer])},
    }


def store_page(directory, layer, row, total=1):
    raw = {
        "type": "FeatureCollection", "numberMatched": total, "numberReturned": 1, "timeStamp": STAMP,
        "crs": {"properties": {"name": "urn:ogc:def:crs:EPSG::4326"}}, "features": [row],
    }
    (directory / (layer + "-0.json")).write_text(json.dumps(raw))


def test_unclipped_and_outside():
    layer = "hy_watercourse"
    raw = feature(layer)
    raw["geometry"]["coordinates"] = [[145, -37.79], [145.9, -37.79]]
    result = hydro.record(layer, raw)
    assert result["geometry"] == raw["geometry"]
    assert result["vicmap"]["qualityId"] == 0
    assert result["vicmap"]["created"] == STAMP
    raw["geometry"]["coordinates"] = [[145.28, -37.79], [145.296, -37.74]]
    assert hydro.record(layer, raw) is None


@pytest.mark.parametrize(("field", "value"), [
    ("feature_quality_id", -1), ("ufi", 0), ("pfi", True), ("ufi", 2**32),
    ("create_date_ufi", "2026-12-14"), ("feature_type_code", "unknown"),
    ("feature_type_code", "wb_lake"),
])
def test_invalid_metadata(field, value):
    layer = "hy_water_struct_point"
    raw = feature(layer)
    raw["properties"][field] = value
    with pytest.raises(ValueError):
        hydro.record(layer, raw)


def test_invalid_shape():
    raw = feature("hy_water_point")
    raw["geometry"]["coordinates"] = [-37.79, 145.31]
    with pytest.raises(ValueError):
        hydro.record("hy_water_point", raw)
    polygon = feature("hy_water_area_polygon")
    polygon["geometry"]["coordinates"] = [[START, END, [145.32, -37.79], [145.31, -37.78], START]]
    with pytest.raises(ValueError):
        hydro.record("hy_water_area_polygon", polygon)


def test_partial_refresh_does_not_replace_release(tmp_path):
    dest = tmp_path / "hydro.json"
    for i, layer in enumerate(hydro.LAYERS, 1):
        store_page(tmp_path, layer, feature(layer, i))
    hydro.build(tmp_path, dest)
    checked = dest.read_bytes()
    assert dest.with_suffix(".sha256").read_text() == hashlib.sha256(checked).hexdigest()
    assert len(json.loads(checked)["sources"]) == 5
    layer = "hy_water_struct_point"
    for item, total in [(feature(layer, 1), 1), (feature(layer, 90), 2), (feature(layer, 91), 1)]:
        if item["properties"]["ufi"] == 91:
            item["properties"]["feature_type_code"] = "unexpected"
        store_page(tmp_path, layer, item, total)
        with pytest.raises(ValueError):
            hydro.build(tmp_path, dest)
        assert dest.read_bytes() == checked
        assert dest.with_suffix(".sha256").read_text() == hashlib.sha256(checked).hexdigest()
