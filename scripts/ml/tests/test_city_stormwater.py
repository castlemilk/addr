"""The stormwater export is a proximity inventory, independent of parcel identity."""

import json

import numpy as np
import pytest
import shapely as sh
from scripts.ml import city_stormwater as sw

X, Y = 144.95, -37.81
STAMP = "2026-12-14T00:00:00Z"


def fixture():
    line = sh.LineString([(X-.0015, Y+.0001), (X+.0015, Y+.0001)])
    pipe = {"ref": 1, "carrying": "Stormwater", "upstr_pit": 2, "dnstr_pit": 3, "depth": 0}
    return {
        sw.BOUNDARY: ({}, [{"name": "City of Melbourne"}], [sh.box(X-.01, Y-.01, X+.01, Y+.01)]),
        sw.PITS: ({}, [{"asset_number": 1}, {"asset_number": 2}],
                  [sh.Point(X, Y), sh.Point(line.coords[-1])]),
        sw.PIPES: ({}, [pipe], [line]),
    }


def test_search_measures_nearest_segment_and_keeps_unseen_pit_reference():
    inputs = fixture()
    result = sw.prepare(inputs, [(X, Y), (X, Y+.009), (X, Y+.011)])
    full, empty = result["pins"]
    assert empty["matches"] == []
    assert [m["key"] for m in full["matches"]] == ["pit-1", "pipe-1"]
    point, crossing = full["matches"]
    assert point["distanceM"] == 0
    assert 11 < crossing["distanceM"] < 11.2
    assert crossing["nearestLon"] == pytest.approx(X, abs=1e-7)
    assert crossing["nearestLat"] == pytest.approx(Y+.0001, abs=1e-7)
    pit, pipe = result["assets"]
    assert pit["asset"]["reference"] == 1
    assert pipe["asset"]["attributes"]["depth"] == "0"
    # Both ends lie outside the search. Keep the entire line, plus independent
    # references for a matching pit at its last vertex and an absent one.
    assert pipe["geometry"] == sh.geometry.mapping(inputs[sw.PIPES][2][0])
    assert pipe["asset"]["upstream"] == {"number": 2, "endpointGapM": 0}
    assert pipe["asset"]["downstream"] == {"number": 3}
    assert sw.endpoint_gap(sh.reverse(inputs[sw.PIPES][2][0]), inputs[sw.PITS][2][1]) == 0


def test_compare_full_distance_before_rounding_and_respect_boundary_holes():
    boundary = sh.box(X-.02, Y-.02, X+.02, Y+.02) - sh.box(X+.005, Y+.005, X+.01, Y+.01)
    points = np.array([sh.Point(*sw.GEOD.fwd(X, Y, 90, d)[:2]) for d in (59.9998, 60.0002)])
    matches = sw.neighbourhoods([(X, Y), (X+.006, Y+.006)], boundary, [("in",), ("out",)], points)
    assert len(matches) == 1
    assert [(m["key"], m["distanceM"]) for m in matches[0]["matches"]] == [("in", 60)]
    with pytest.raises(ValueError, match="No registered"):
        sw.neighbourhoods([(X+.006, Y+.006)], boundary, [], np.array([], dtype=object))


def test_reject_duplicate_misidentified_or_unusable_records():
    inputs = fixture()
    inputs[sw.PITS][1][1]["asset_number"] = 1
    with pytest.raises(ValueError, match="Duplicate"):
        sw.prepare(inputs, [(X, Y)])
    row = inputs[sw.PIPES][1][0]
    line = inputs[sw.PIPES][2][0]
    for invalid in (True, -1, "7", 3.5, 2**32):
        with pytest.raises(ValueError):
            sw.feature_key(sw.PIPES, {**row, "ref": invalid}, line)
    with pytest.raises(ValueError, match="contents"):
        sw.feature_key(sw.PIPES, {**row, "carrying": "Unknown"}, line)
    with pytest.raises(ValueError, match="pit"):
        sw.feature_key(sw.PITS, {"asset_number": 0}, sh.Point(X, Y))
    for absent in (None, 0):
        partial = {**row, "ref": absent}
        key, ref = sw.feature_key(sw.PIPES, partial, line)
        assert ref is None and key.startswith("pipe-local-")
        assert key == sw.feature_key(sw.PIPES, dict(reversed(partial.items())), line)[0]
        assert key != sw.feature_key(sw.PIPES, partial, sh.reverse(line))[0]


def test_validate_export_against_catalogue_before_spatial_indexing():
    fields = {"title": "Pits", "records_count": 2, "license_url": sw.LICENCE, "data_processed": STAMP,
              "publisher": "data.melbourne.vic.gov.au"}
    metadata = {"dataset_id": sw.PITS, "data_visible": True, "metas": {"default": fields}}
    feature = {"type": "Feature", "properties": {}, "geometry": sh.geometry.mapping(sh.Point(X, Y))}
    other = {**feature, "geometry": sh.geometry.mapping(sh.Point(X+.001, Y+.001))}
    data = {"type": "FeatureCollection", "features": [feature, other]}

    def check(meta=metadata, payload=data, retrieved=STAMP):
        return sw.source(sw.PITS, json.dumps(meta).encode(), json.dumps(payload).encode(), retrieved)

    info, rows, _ = check()
    assert len(rows) == info["records"] == 2
    assert info["sha256"] != info["metadataSha256"]
    for change in ({"data_visible": False}, {"dataset_id": sw.PIPES},
                   {"metas": {"default": {**fields, "license_url": ""}}}):
        with pytest.raises(ValueError):
            check(meta={**metadata, **change})
    for bad in ([], [feature], [other, {**feature, "geometry": sh.geometry.mapping(sh.Point(Y, X))}]):
        with pytest.raises(ValueError):
            check(payload={**data, "features": bad})
    with pytest.raises(ValueError, match="time zone"):
        check(retrieved="2026-12-14")
