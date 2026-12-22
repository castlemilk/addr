"""Compare an authorised local GDA2020 / MGA 55 bare-earth GeoTIFF with
independent AHD survey points. No downloads or changes to the terrain release.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import Window

from .terrain import Grid
from .vicmap_streets import BOUNDS

CRS = "EPSG:7855"
AHD = {"AHD", "AHD HEIGHT", "AUSTRALIAN HEIGHT DATUM", "EPSG:5711", "5711"}


def sha256(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metadata(path):
    """Accept the provider's attributes or a single footprint feature."""
    data = json.loads(path.read_text())
    if isinstance(data, dict) and "features" in data:
        features = data["features"]
        if not isinstance(features, list) or len(features) != 1:
            raise ValueError("Provide one source record per raster")
        data = features[0]
    if isinstance(data, dict):
        data = data.get("properties", data.get("attributes", data))
    if not isinstance(data, dict):
        raise ValueError("Use a provider record or a single footprint with properties")
    if data.get("horizontal_crs") not in ("GDA2020", CRS) or str(data.get("vertical_crs")).upper() not in AHD:
        raise ValueError("Expected GDA2020 and Australian Height Datum provenance")
    name = data.get("filename")
    if not isinstance(name, str) or not name.strip() or not data.get("source_date"):
        raise ValueError("Identify a dated source record")
    # The Vicmap catalogue identifies its DEM product in the source name.
    # An explicit surface declaration always takes precedence.
    product = data.get("surface", data.get("product"))
    if product is None:
        ground = re.search(r"(?:^|[_.-])dem(?:\d|[_.-]|$)", name.lower())
    else:
        ground = str(product).strip().lower() in ("dem", "bare-earth", "bare earth")
    if not ground:
        raise ValueError("Identify a bare-earth DEM source record")
    spacing = float(str(data["source_resolution"]).lower().removesuffix("m"))
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("Invalid source spacing in metres")
    return data, spacing


def read_points(path):
    points, coordinates = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = (row["id"] or "").strip()
            x, y, z = (float(row[k]) for k in ("easting", "northing", "height_ahd_m"))
            if not name or name in points or (x, y) in coordinates or not all(map(math.isfinite, (x, y, z))):
                raise ValueError("Use distinct, named checkpoints with finite coordinates and heights")
            points[name] = x, y, z
            coordinates.add((x, y))
    if not points:
        raise ValueError("Provide independent survey checkpoints")
    return points


def check_raster(src, spacing):
    if src.driver != "GTiff" or src.count != 1 or src.crs != CRS:
        raise ValueError("Expected a single-band EPSG:7855 GeoTIFF")
    a = src.transform
    if not all(map(math.isfinite, a)) or a.b or a.d or abs(a.a - spacing) > 1e-8 or abs(a.e + spacing) > 1e-8:
        raise ValueError("Expected a north-up grid matching the declared metre spacing")
    if (src.units[0] or "m").lower() not in ("m", "metre", "metres", "meter", "meters"):
        raise ValueError("Heights must be in metres")
    for tags in (src.tags(), src.tags(1)):
        for key in ("VERTICAL_DATUM", "VERTICAL_CRS", "VERT_DATUM"):
            if key in tags and tags[key].strip().upper() not in AHD:
                raise ValueError("Conflicting vertical datum in the GeoTIFF")
    if not math.isfinite(src.scales[0]) or not math.isfinite(src.offsets[0]) or not src.scales[0]:
        raise ValueError("Invalid band scale or offset")


def heights(src, x, y, width, height):
    samples = src.read(1, window=Window(x, y, width, height), masked=True, out_dtype="float64")
    return samples.filled(np.nan) * src.scales[0] + src.offsets[0]


def pixel(src, x, y):
    """Native metres to fractional pixel corners on the validated north-up grid."""
    a = src.transform
    return (x - a.c) / a.a, (y - a.f) / a.e


def coverage(src, bounds):
    w, s, e, n = bounds
    if not all(map(math.isfinite, bounds)) or w >= e or s >= n:
        raise ValueError("Use a positive rectangular window in MGA 55 metres")
    # Count centres in the requested rectangle, including any outside this file.
    first, last = pixel(src, w, n), pixel(src, e, s)
    x0, y0, x1, y1 = (math.ceil(c - .5) for c in (*first, *last))
    count = (x1 - x0) * (y1 - y0)
    if count <= 0:
        raise ValueError("The requested window has no sample centres")
    left, top, right, bottom = max(0, x0), max(0, y0), min(x1, src.width), min(y1, src.height)
    inside = max(0, right - left) * max(0, bottom - top)
    good = 0
    has_nonzero_height = False
    for y in range(top, bottom, 512):
        for x in range(left, right, 512):
            samples = heights(src, x, y, min(right - x, 512), min(bottom - y, 512))
            valid = np.isfinite(samples)
            good += int(valid.sum())
            has_nonzero_height = has_nonzero_height or np.any(samples[valid])
    # A WCS export outside coverage can lack a nodata mask. Check the
    # entire window after band calibration, leaving individual zeros valid.
    if good > 1 and not has_nonzero_height:
        raise ValueError("All supported heights are zero. Check for a blank export and confirm source coverage.")
    return {"bounds": bounds, "centres": count, "valid": good, "outside_raster": count - inside, "no_data": inside - good}


def compare(src, points, bounds):
    errors, skipped = {}, {}
    w, s, e, n = bounds
    for name, (x, y, measured) in points.items():
        if not (w <= x < e and s < y <= n):
            skipped[name] = "outside_window"
            continue
        u, v = pixel(src, x, y)
        col, row = math.floor(u - .5), math.floor(v - .5)
        if not (0 <= col < src.width - 1 and 0 <= row < src.height - 1):
            skipped[name] = "outside_interpolation_support"
            continue
        grid = Grid(col, row, heights(src, col, row, 2, 2))
        value = float(grid.sample([(u, v)])[0])
        if math.isfinite(value):
            errors[name] = value - measured
        else:
            skipped[name] = "no_data"
    report = {"checked": len(errors), "skipped": skipped, "residuals_m": errors}
    if errors:
        residuals = np.array(list(errors.values()))
        absolute = abs(residuals)
        worst = max(errors, key=lambda key: abs(errors[key]))
        report.update(bias_m=float(residuals.mean()), mae_m=float(absolute.mean()),
                      rmse_m=float(np.sqrt(np.mean(residuals ** 2))), p90_m=float(np.percentile(absolute, 90)),
                      worst_id=worst, worst_residual_m=errors[worst])
    return report


def inspect(dem, source, checkpoints, bounds=None):
    record, spacing = metadata(source)
    points = read_points(checkpoints)
    with rasterio.Env(PROJ_NETWORK="OFF"), rasterio.open(dem.resolve(strict=True), driver="GTiff") as src:
        check_raster(src, spacing)
        if bounds is None:
            # This transform selects the district window only. Checkpoint
            # coordinates are already native survey metres and never reprojected.
            bounds = transform_bounds("EPSG:4326", CRS, *BOUNDS)
        window = coverage(src, bounds)
        report = compare(src, points, bounds)
    return {
        "source": record["filename"], "source_date": record["source_date"], "crs": CRS, "declared_datum": "AHD",
        "spacing_m": spacing, "sha256": {"tiff": sha256(dem), "source": sha256(source), "points": sha256(checkpoints)},
        "coverage": window, "checkpoints": report,
        "complete": window["valid"] == window["centres"] and report["checked"] == len(points),
        "note": "Residuals are DEM minus survey. Complete coverage does not establish accuracy or approve replacement.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dem", type=Path)
    parser.add_argument("--source", required=True, type=Path, help="Provider metadata or single Vicmap DEM footprint")
    parser.add_argument("--checkpoints", required=True, type=Path, help="CSV with id,easting,northing,height_ahd_m")
    parser.add_argument("--bounds", nargs=4, type=float, metavar=("WEST", "SOUTH", "EAST", "NORTH"),
                        help="Optional native MGA 55 rectangle. Defaults to the Mooroolbark district window.")
    args = parser.parse_args()
    try:
        report = inspect(args.dem, args.source, args.checkpoints, args.bounds)
    except (csv.Error, KeyError, OSError, TypeError, ValueError, OverflowError, rasterio.errors.RasterioError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
