"""Offline checks on a synthetic inclined plane and unambiguous survey points."""

import json
import math
import sys

import numpy as np
import pytest

rio = pytest.importorskip("rasterio")
check = pytest.importorskip("scripts.ml.dem_preflight")

WEST, NORTH = 350000, 5820000
BOUNDS = (WEST, NORTH - 3, WEST + 3, NORTH)
HEADER = "id,easting,northing,height_ahd_m\n"


@pytest.fixture
def files(tmp_path):
    dem, source, points = (tmp_path / name for name in ("plane.tif", "footprint.json", "points.csv"))
    with rio.open(dem, "w", driver="GTiff", dtype="float32", width=6, height=6, count=1,
                  nodata=-9999, crs="EPSG:7855", transform=rio.Affine(.5, 0, WEST, 0, -.5, NORTH)) as src:
        row, col = np.mgrid[:6, :6]
        src.write((100 + 2 * col + row).astype("float32"), 1)
    attrs = {"filename": "test_dem50cm", "source_date": "2025-11-13", "horizontal_crs": "GDA2020",
             "vertical_crs": "AHD", "source_resolution": "0.5m"}
    source.write_text(json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": attrs}]}))
    points.write_text(HEADER + "a,350001,5819999,103.5\nb,350001.5,5819998.5,108.5\nc,350000.75,5819999.25,103\n")
    return dem, source, points


def test_preflight(files):
    original = [p.read_bytes() for p in files]
    result = check.inspect(*files, BOUNDS)
    assert result["complete"] and result["spacing_m"] == .5
    assert result["coverage"] == {"bounds": BOUNDS, "centres": 36, "valid": 36, "outside_raster": 0, "no_data": 0}
    report = result["checkpoints"]
    assert report["residuals_m"] == {"a": 1, "b": -1, "c": 0}
    assert report["bias_m"] == 0 and report["mae_m"] == pytest.approx(2 / 3)
    assert report["p90_m"] == 1 and report["rmse_m"] == pytest.approx(math.sqrt(2 / 3))
    assert [p.read_bytes() for p in files] == original
    assert result["sha256"]["tiff"] == check.sha256(files[0])


def test_internal_hole_and_outside_pixels(files):
    with rio.open(files[0], "r+") as src:
        data = src.read(1)
        data[1, 1] = src.nodata
        src.write(data, 1)
    result = check.inspect(*files, (WEST - 1, NORTH - 3, WEST + 3, NORTH))
    report = result["checkpoints"]
    assert not result["complete"]
    assert result["coverage"]["outside_raster"] == 12
    assert result["coverage"]["valid"] == 35 and result["coverage"]["no_data"] == 1
    assert report["skipped"] == {"a": "no_data", "c": "no_data"}
    assert report["residuals_m"] == {"b": -1}


def test_zero_filled_export_without_nodata(files):
    # The national 5 m service can return a full zero array outside coverage.
    with rio.open(files[0], "r+") as src:
        src.nodata = None
        src.write(np.zeros((6, 6), dtype="float32"), 1)
    with pytest.raises(ValueError, match="zero"):
        check.inspect(*files, BOUNDS)
    # A real zero in a grid with relief is still a valid measurement.
    with rio.open(files[0], "r+") as src:
        data = src.read(1)
        data[0, 0] = 2
        src.write(data, 1)
    assert check.inspect(*files, BOUNDS)["coverage"]["valid"] == 36


def test_zero_raw_band_with_nonzero_offset(files):
    with rio.open(files[0], "r+") as src:
        src.write(np.zeros((6, 6), dtype="float32"), 1)
        src.offsets = [104]
    assert check.inspect(*files, BOUNDS)["complete"]


def test_checkpoints_missing_support(files):
    files[2].write_text(HEADER + "edge,350000.03,5819999,3\naway,350004,5819999,0\n")
    result = check.inspect(*files, BOUNDS)
    assert not result["complete"]
    assert result["checkpoints"] == {"checked": 0, "residuals_m": {},
                                     "skipped": {"edge": "outside_interpolation_support", "away": "outside_window"}}
    with pytest.raises(ValueError, match="positive"):
        check.inspect(*files, (0, 0, 0, 1))


def test_respect_band_calibration(files):
    with rio.open(files[0], "r+") as src:
        src.scales, src.offsets = [2], [-100]
    assert check.inspect(*files, BOUNDS)["checkpoints"]["residuals_m"]["a"] == 5.5


@pytest.mark.parametrize(("key", "value", "reason"), [
    ("vertical_crs", "ellipsoidal", "Datum"), ("horizontal_crs", "GDA94", "GDA2020"),
    ("source_resolution", "1m", "spacing"), ("source_resolution", "nan", "spacing"),
    ("source_date", None, "dated"), ("filename", "ortho", "bare-earth"), ("surface", "DSM", "bare-earth"),
])
def test_incompatible_record(files, key, value, reason):
    data, _ = check.metadata(files[1])
    data[key] = value
    files[1].write_text(json.dumps(data))
    with pytest.raises(ValueError, match=reason):
        check.inspect(*files, BOUNDS)


def test_custom_record(files):
    data, _ = check.metadata(files[1])
    files[1].write_text(json.dumps({"attributes": dict(data, filename="ground", surface="bare-earth")}))
    assert check.inspect(*files, BOUNDS)["source"] == "ground"
    files[1].write_text('{"features":[]}')
    with pytest.raises(ValueError, match="one source"):
        check.metadata(files[1])


def test_conflicting_raster(files):
    with rio.open(files[0], "r+") as src:
        src.update_tags(1, VERTICAL_CRS="unknown")
    with pytest.raises(ValueError, match="vertical datum"):
        check.inspect(*files, BOUNDS)
    with rio.open(files[0], "r+") as src:
        src.crs = "EPSG:4326"
    with pytest.raises(ValueError, match="EPSG:7855"):
        check.inspect(*files, BOUNDS)


@pytest.mark.parametrize("rows", ["", "a,1,2,3\na,4,5,6", "x,1,2,3\ny,1,2,4", "x,1,2,nan", ",1,2,3"])
def test_bad_points(files, rows):
    files[2].write_text(HEADER + rows)
    with pytest.raises(ValueError, match="checkpoints"):
        check.read_points(files[2])


def test_command_returns_nonzero_for_gaps(files, monkeypatch, capsys):
    dem, source, points = map(str, files)
    args = ["preflight", dem, "--source", source, "--checkpoints", points, "--bounds", *map(str, BOUNDS)]
    monkeypatch.setattr(sys, "argv", args)
    assert check.main() == 0
    assert json.loads(capsys.readouterr().out)["complete"]
    args[-1] = str(NORTH + .5)
    assert check.main() == 1
    assert json.loads(capsys.readouterr().out)["coverage"]["outside_raster"] == 6
