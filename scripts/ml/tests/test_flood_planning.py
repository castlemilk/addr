"""Vicmap Planning coverage and provenance, with invented fixture geometry."""

import copy
import json

import pytest
import shapely as shp
from scripts.ml import flood_planning as fp


def feature(code, ufi=1, left=145.0, right=145.0005):
    return {
        "type": "Feature",
        "properties": {"ufi": ufi, "zone_code": code, "lga": "TEST", "zone_description": "Test"},
        "geometry": json.loads(shp.to_geojson(shp.box(left, -38.001, right, -37.999))),
    }


def page(*rows):
    return {
        "type": "FeatureCollection",
        "numberMatched": len(rows),
        "numberReturned": len(rows),
        "timeStamp": "2026-01-01T00:00:00Z",
        "crs": {"properties": {"name": "urn:ogc:def:crs:EPSG::4326"}},
        "features": rows,
    }


def test_intersections_are_clipped_and_not_double_counted():
    window = shp.box(144.99, -38.01, 145.01, -37.99)
    lot = shp.box(145, -38.001, 145.001, -38)
    records = [*fp.check(page(feature("SBO1"), feature("LSIO", 2)), "plan_overlay"),
               *fp.check(page(feature("UFZ")), "plan_zone")]
    coverage = fp.Coverage(window, records)
    result = coverage.for_lot(lot)
    assert result["percent"] == 50
    assert len(result["controls"]) == 3
    for c in result["controls"]:
        assert lot.covers(shp.from_geojson(json.dumps(c["geometry"])))
        assert c["areaM2"] == result["areaM2"]
    hole = shp.box(145.0001, -38.0008, 145.0004, -38.0002)
    assert coverage.for_lot(lot.difference(hole))["percent"] == pytest.approx(100 * .32 / .82, abs=.01)
    # Touching the boundary alone is not an area overlap.
    assert coverage.for_lot(shp.box(145.0005, -38.001, 145.001, -38)) == {"percent": 0, "areaM2": 0, "controls": []}
    assert coverage.for_lot(shp.box(145, -38.001, 145.02, -38)) is None
    assert coverage.for_lot(shp.Polygon()) is None
    assert coverage.for_lot(shp.LineString([[145, -38], [145, -38.001]])) is None


def test_tiny_clips_stay_distinct_from_no_overlap_and_complete_coverage():
    window = shp.box(144.99, -38.01, 145.01, -37.99)
    lot = shp.box(145, -38.001, 145.001, -38)

    def clipped(right):
        return fp.Coverage(window, fp.check(page(feature("SBO", right=right)), "plan_overlay")).for_lot(lot)

    assert 0 < clipped(145.00000002)["percent"] < 0.005
    assert 99.995 < clipped(145.00099998)["percent"] < 100
    assert clipped(145.001)["percent"] == 100


@pytest.mark.parametrize("code", ["FMZ", "FMZ1", "FMO", "FMO1", "FMOM2", "FMOH", "FMOVH12"])
def test_flood_reform_schedules_retain_code_and_source(code):
    layer = "plan_zone" if code.startswith("FMZ") else "plan_overlay"
    rows = page(feature(code))
    window = shp.box(144.99, -38.01, 145.01, -37.99)
    lot = shp.box(145, -38.001, 145.001, -38)
    control, = fp.Coverage(window, fp.check(rows, layer)).for_lot(lot)["controls"]
    assert (control["layer"], control["code"]) == (layer, code)
    with pytest.raises(ValueError, match="Review new"):
        list(fp.check(rows, "plan_zone" if layer == "plan_overlay" else "plan_overlay"))
    with pytest.raises(ValueError, match="Review new"):
        list(fp.check(page(feature("FMOX1")), layer))


def test_rejects_incomplete_duplicate_or_unrecognised_coverage():
    rows = page(feature("FO"), feature("DDO1", 2))
    assert [k for _, k in fp.check(rows, "plan_overlay")] == ["FO"]
    for key in ("numberMatched", "numberReturned"):
        with pytest.raises(ValueError):
            list(fp.check({**rows, key: 10}, "plan_overlay"))
    with pytest.raises(ValueError):
        list(fp.check(page(feature("FO"), feature("FO")), "plan_overlay"))
    invalid = copy.deepcopy(rows)
    invalid["features"][1]["properties"]["zone_description"] = "New flood class"
    with pytest.raises(ValueError, match="Review new"):
        list(fp.check(invalid, "plan_overlay"))


def test_frozen_layers_must_match_the_manifest(tmp_path):
    cache = tmp_path / "cache"
    for name in fp.REGIONS:
        for layer in fp.SOURCES:
            code = "UFZ" if layer == "plan_zone" else "SBO"
            (tmp_path / f"{name}-{layer}.json").write_text(json.dumps(page(feature(code))))
    fp.freeze(cache, local=tmp_path)
    _, sources = fp.read(cache)
    assert set(sources) == set(fp.REGIONS)
    file = next((cache / (cache / "current").read_text().strip()).glob("*-plan_zone.json"))
    file.write_text(file.read_text() + " ")
    with pytest.raises(ValueError, match="manifest"):
        fp.read(cache)
