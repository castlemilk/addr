"""Projection, selection and coverage tests for inner Melbourne context."""
from __future__ import annotations

import hashlib
import json
from urllib.parse import parse_qs, urlparse

import pytest
import shapely as sh
from pyproj import Geod, Transformer
from scripts.ml import vicmap_surroundings as vc
from scripts.ml.vicmap_streets import query

X, Y = 144.95, -37.815
MGA = Transformer.from_crs(4326, 7855, always_xy=True)
GEOD = Geod(ellps="WGS84")


def metadata(layer, i, **props):
    return vc.attributes(layer, {"ufi": i, "pfi": str(i+100), "status": "A", "z_level": "G", **props})


def test_filter_approved_ground_without_assigning_other_levels():
    for key, code in [("z_level", "A1"), ("z_level", "B1"), ("z_level", "S"), ("status", "P")]:
        assert metadata(vc.PARCELS, 1, **{key: code}) is None
    assert metadata(vc.RESERVES, 3, z_level="S") is None
    assert metadata(vc.ROADS, 4, feature_type_code="tunnel")["featureType"] == "tunnel"
    for invalid in (False, "5.1", "1a", None, 0, -2):
        with pytest.raises(ValueError, match="identifier"):
            metadata(vc.PARCELS, 1, pfi=invalid)


def test_pin_holes_shared_edges_and_a_second_eligible_polygon():
    parcel = sh.box(X-.001, Y-.001, X+.001, Y+.001)
    void = sh.box(X-.0001, Y-.0001, X+.0001, Y+.0001)
    corner = sh.box(X, Y, X+.0001, Y+.0001)
    result = vc.select([
        (metadata(vc.PARCELS, 1), sh.MultiPolygon([parcel-void])),
        (metadata(vc.PARCELS, 2), sh.MultiPolygon([corner])),
        (metadata(vc.PARCELS, 3), sh.MultiPolygon([parcel])),
        (metadata(vc.RESERVES, 7), void),
    ], [(X, Y)])
    matches = result["pins"][0]["matches"]
    assert {r["ufi"]: r["relation"] for r in matches} == {
        "1": "nearby", "2": "boundary", "3": "inside", "7": "inside",
    }
    assert 8 < matches[-1]["distanceM"] < 9
    assert len(result["records"]) == 4


def test_selection_before_rounding_preserves_whole_lines_and_drops_partial_windows():
    crossing = sh.LineString([(X-.0025, Y), (X, Y), (X+.0025, Y)])
    points = [GEOD.fwd(X, Y, 90, d)[:2] for d in (119.9998, 120.0002)]
    lines = [crossing, *(sh.LineString([p, (p[0]+.003, p[1])]) for p in points)]
    result = vc.select([(metadata(vc.ROADS, i+1, feature_type_code="road"), line) for i, line in enumerate(lines)],
                       [(X, Y), (X-.006, Y+.004), (vc.BOUNDS[0]+.001, Y)])
    full, empty = result["pins"]
    assert empty["matches"] == []
    assert [(m["ufi"], m["distanceM"]) for m in full["matches"]] == [("1", 0), ("2", 120)]
    assert result["records"][0]["geometry"] == sh.geometry.mapping(crossing)
    with pytest.raises(ValueError, match="complete"):
        vc.select([], [(vc.BOUNDS[0], Y)])


def test_district_tiles_use_all_records_across_edges_and_preserve_distinct_pins(tmp_path):
    # Two pins on either side of 144.95 degrees fall in different cache tiles.
    pins = [(X-.0001, Y), (X+.0001, Y)]
    assert vc.tile_key(*pins[0]) != vc.tile_key(*pins[1])
    line = sh.LineString([(X+.0003, Y-.001), (X+.0003, Y+.001)])
    rows = [(metadata(vc.ROADS, 10, feature_type_code="road"), line)]
    meta = {"schema": 1, "radiusM": 120, "sources": [], "bounds": vc.BOUNDS}
    points = [*pins, pins[0], (145.3125, -37.79)]
    index = vc.district_tiles(rows, points, meta, tmp_path)
    assert index == vc.district_tiles(rows, reversed(points), meta, tmp_path)
    assert len(index["tiles"]) == 2
    distances = []
    for pin in pins:
        digest = index["tiles"][vc.tile_key(*pin)]
        raw = (tmp_path/(digest+".json")).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        tile = json.loads(raw)
        assert tile["pins"] == vc.select(rows, [pin])["pins"]
        assert len(tile["records"]) == 1
        distances.append(tile["pins"][0]["matches"][0]["distanceM"])
    assert distances[0] > distances[1] > 0
    with pytest.raises(ValueError, match="district coverage"):
        vc.district_tiles(rows, [(145.3125, -37.79)], meta, tmp_path)


def test_projected_wfs_pages_are_distinct_from_existing_lonlat_downloads(tmp_path):
    assert parse_qs(urlparse(query(vc.PARCELS)).query)["srsName"] == ["EPSG:4326"]
    x, y = MGA.transform(X, Y)
    shape = sh.MultiPolygon([sh.box(x, y, x+10, y+10)])
    source = {
        "type": "FeatureCollection", "timeStamp": "2026-12-14T00:00:00Z", "numberMatched": 1, "numberReturned": 1,
        "crs": {"properties": {"name": "urn:ogc:def:crs:EPSG::7855"}},
        "features": [{"type": "Feature", "properties": {"ufi": 1, "pfi": "2", "status": "A", "z_level": "G"},
                      "geometry": sh.geometry.mapping(shape)}],
    }
    path = tmp_path/"parcel_view-0.json"
    path.write_text(json.dumps(source))
    pages, rows = vc.read_layer(vc.PARCELS, tmp_path, False)
    assert len(pages) == len(rows) == 1
    q = parse_qs(urlparse(pages[0]["download"]).query)
    assert q["srsName"] == ["EPSG:7855"]
    assert q["bbox"][0].endswith("urn:ogc:def:crs:EPSG::4326")
    assert rows[0][0]["pfi"] == "2"
    assert sh.transform(rows[0][1], MGA.transform, interleaved=False).equals_exact(shape, .0001)
    for bad in ({"crs": {"properties": {"name": "urn:ogc:def:crs:EPSG::4326"}}}, {"numberMatched": 2}):
        path.write_text(json.dumps({**source, **bad}))
        with pytest.raises(ValueError, match="Incomplete"):
            vc.read_layer(vc.PARCELS, tmp_path, False)
    source["features"][0]["geometry"] = sh.geometry.mapping(sh.MultiPolygon([sh.box(X, Y, X+.001, Y+.001)]))
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="coordinate"):
        vc.read_layer(vc.PARCELS, tmp_path, False)
