"""Bind the earlier Christchurch laser flight to ridge inference and reserve the later flight for scoring."""

import json
from concurrent.futures import ThreadPoolExecutor
from functools import cache, lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import rasterio
from rasterio.windows import from_bounds

from ..scene_training import atomic_json
from . import teacher_elevation
from . import train_fold_retrace as nz
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .reserve_weak_ridge_roofs import MANIFEST, WORK

OLDER = "christchurch_2020-2021"
HEIGHTS = MANIFEST.with_name("linz-weak-ridge-height-sources.json")
ORIGIN = "https://nz-elevation.s3.ap-southeast-2.amazonaws.com/"


def fetch_asset(request):
    role, name, bounds = request
    prefix = teacher_elevation.ELEVATION[OLDER]["layers"][role]["prefix"]
    with urlopen(ORIGIN + prefix + name + ".json", timeout=30) as response:
        item = json.load(response)
    asset = item["assets"]["visual"]
    checksum = asset["file:checksum"]
    if not checksum.startswith("1220") or len(checksum) != 68:
        raise ValueError("Expected the source SHA-256 multihash")
    checksum = checksum[4:]
    url = ORIGIN + prefix + Path(asset["href"]).name
    dest = WORK / OLDER / role / (name + ".tiff")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or digest(dest) != checksum:
        with NamedTemporaryFile(dir=dest.parent, suffix=".download", delete=False) as f:
            tmp = Path(f.name)
        try:
            for attempt in range(3):
                try:
                    _, _, got = teacher_elevation._download(url, tmp)
                    if got != checksum:
                        raise ValueError("Source laser checksum mismatch")
                    tmp.replace(dest)
                    break
                except (OSError, ValueError):
                    if attempt == 2:
                        raise
        finally:
            tmp.unlink(missing_ok=True)
    with rasterio.open(dest) as ds:
        if (ds.crs.to_epsg(), ds.res) != (2193, (1.0, 1.0)) or not np.allclose(
            ds.bounds, bounds, rtol=0, atol=0.001
        ):
            raise ValueError("Older flight has a different grid")
    prop = item["properties"]
    print("Verified", role, name, flush=True)
    return dict(
        tile=name,
        role=role,
        bounds=bounds,
        sha256=checksum,
        url=url,
        start=prop["start_datetime"],
        end=prop["end_datetime"],
    )


def fetch():
    catalog = read(nz.ELEVATION / "catalog.json")
    req = [
        (role, name, tile["bounds"])
        for role in ("dsm", "dem")
        for name, tile in sorted(catalog["layers"][role]["tiles"].items())
        if (nz.ELEVATION / role / (name + ".tiff")).is_file()
    ]
    with ThreadPoolExecutor(6) as pool:
        assets = list(pool.map(fetch_asset, req))
    reg = dict(
        epoch=OLDER,
        crs="EPSG:2193",
        verticalDatum="NZVD2016",
        licence="CC BY 4.0",
        publisher="Toitū Te Whenua LINZ, Christchurch City Council, Environment Canterbury and Landpro",
        assets=assets,
        judgeManifest=digest(nz.ELEVATION.parent / "manifest.json"),
    )
    if HEIGHTS.exists() and read(HEIGHTS) != reg:
        raise ValueError("Pinned laser flight changed")
    atomic_json(HEIGHTS, reg)


@cache
def verified(path, sha):
    if digest(path) != sha:
        raise ValueError(f"Laser source checksum changed: {path.name}")


@lru_cache(maxsize=2)
def sources(epoch):
    old = read(HEIGHTS)
    if epoch == "older":
        return {
            role: [
                (WORK / OLDER / role / (a["tile"] + ".tiff"), a["sha256"], a["bounds"])
                for a in old["assets"]
                if a["role"] == role
            ]
            for role in ("dsm", "dem")
        }
    if epoch != "judge":
        raise ValueError("Unknown Christchurch laser flight")
    contemporary = nz.ELEVATION.parent / "manifest.json"
    if digest(contemporary) != old["judgeManifest"]:
        raise ValueError("Judging survey changed")
    recent = read(contemporary)["entries"]
    catalog = read(nz.ELEVATION / "catalog.json")
    return {
        role: [
            (
                nz.ELEVATION.parent / a["path"],
                a["sha256"],
                catalog["layers"][role]["tiles"][a["pair"]]["bounds"],
            )
            for a in recent.values()
            if a["role"] == role and a["status"] == "ok" and a["epoch"] == nz.ELEVATION.name
        ]
        for role in ("dsm", "dem")
    }


def read_grid(epoch, role, bounds):
    x, y, right, top = bounds
    grid = np.full((top - y, right - x), np.nan, dtype=np.float32)
    for path, sha, (left, bottom, east, north) in sources(epoch)[role]:
        x0, x1 = max(x, int(left)), min(right, int(east))
        y0, y1 = max(y, int(bottom)), min(top, int(north))
        if x0 >= x1 or y0 >= y1:
            continue
        verified(path, sha)
        with rasterio.open(path) as ds:
            if ds.crs.to_epsg() != 2193 or ds.res != (1.0, 1.0):
                raise ValueError("Height source registration changed")
            grid[top - y1 : top - y0, x0 - x : x1 - x] = ds.read(
                1, window=from_bounds(x0, y0, x1, y1, ds.transform), masked=True
            ).filled(np.nan)
    return grid


def grids(epoch, source_bounds, geometry, g):
    # Crop to this roof plus flank context, on the original one-metre laser grid.
    x, _, _, y = source_bounds
    left, top, right, bottom = geometry.bounds
    bounds = (
        int(np.floor(x + left * g)) - 5,
        int(np.floor(y - bottom * g)) - 5,
        int(np.ceil(x + right * g)) + 5,
        int(np.ceil(y - top * g)) + 5,
    )
    offset = np.array([x - bounds[0] - 0.5, bounds[3] - y - 0.5])
    return read_grid(epoch, "dsm", bounds), read_grid(epoch, "dem", bounds), offset


if __name__ == "__main__":
    fetch()
