"""Register independent public laser rasters to archived crops, using only photograph pixels and eaves."""

import json
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.warp import transform
from rasterio.windows import Window

from . import terrace_samples as data
from .fit_local_terraces import roster
from .local_terrace_trial import CONFIRM_TILES, OUT, WORK, jobs
from .small_eave_returns import digest, read, write

COLLECTION = (
    "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swisssurface3d-raster/items"
)


@lru_cache(maxsize=1)
def aerial_sources():
    specs = data.bank.source_sets() | read(
        data.earlier.OUT.parent / "valley-endpoint-choice/test-sources.json"
    )
    thun = read(data.earlier.OUT.parent / "stepped-eave-review/thun-sources.json")["tiles"][
        "2613-1177"
    ]
    specs["2613-1177"] = dict(
        folder=".run/rear-returns-v2/thun",
        primary=thun,
        year=int(Path(thun["url"]).name.split("_")[1]),
    )
    return specs


def acquire(tile):
    out = WORK / "height-tiles" / (tile + ".tif")
    seal = out.with_suffix(".json")
    if seal.exists() and out.exists() and digest(out) == read(seal)["sha256"]:
        return tile, read(seal)
    x, y = (int(v) * 1000 for v in tile.split("-"))
    xs, ys = transform("EPSG:2056", "EPSG:4326", [x + 500], [y + 500])
    lon, lat = xs[0], ys[0]
    query = f"{COLLECTION}?bbox={lon - 0.00001},{lat - 0.00001},{lon + 0.00001},{lat + 0.00001}&limit=100"
    with urlopen(Request(query, headers={"User-Agent": "addr-roof-research"}), timeout=25) as r:
        items = json.load(r)["features"]
    year = aerial_sources()[tile]["year"]
    options = [
        (abs(int(item["id"].split("_")[1]) - year), item["id"], a)
        for item in items
        if item["id"].endswith("_" + tile)
        for key, a in item["assets"].items()
        if key.endswith("_0.5_2056_5728.tif")
    ]
    if not options:
        raise ValueError(f"No registered laser tile for {tile}")
    _, name, asset = min(options, key=lambda v: v[:2])
    out.parent.mkdir(exist_ok=True, parents=True)
    with urlopen(
        Request(asset["href"], headers={"User-Agent": "addr-roof-research"}), timeout=45
    ) as r:
        with out.with_suffix(".part").open("wb") as f:
            shutil.copyfileobj(r, f)
    out.with_suffix(".part").replace(out)
    with rasterio.open(out) as ds:
        if (
            ds.crs.to_epsg() != 2056
            or ds.count != 1
            or ds.res != (0.5, 0.5)
            or not np.allclose(ds.bounds, (x, y, x + 1000, y + 1000))
        ):
            raise ValueError("Incorrect laser frame")
    s = dict(item=name, url=asset["href"], sha256=digest(out))
    write(seal, s)
    return tile, s


def acquire_all(confirmation=False):
    tiles = sorted(set(data.TRAIN + data.CALIBRATE) | {r["tile"] for _, _, r in jobs()})
    if confirmation:
        tiles = CONFIRM_TILES
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = {}
        for t, seal in pool.map(acquire, tiles):
            print(t, seal["item"], flush=True)
            results[t] = seal
    write(
        OUT / ("confirmation-laser-sources.json" if confirmation else "laser-sources.json"), results
    )


@lru_cache(maxsize=3)
def native(tile):
    folder = Path(aerial_sources()[tile]["folder"])
    with rasterio.open(folder / (tile + ".tif")) as ds:
        small = np.moveaxis(
            ds.read((1, 2, 3), out_shape=(3, 1000, 1000), resampling=Resampling.average), 0, 2
        )
    with rasterio.open(WORK / "height-tiles" / (tile + ".tif")) as ds:
        hm = ds.read(1).astype(np.float32)
        hm[~np.isfinite(hm) | (hm < -100) | (hm > 5000)] = np.nan
    return folder / (tile + ".tif"), cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), hm


def locate(image, g, tile):
    """Find this original photograph in the published ortho; no reference mesh, origin or ID lookup."""
    original, overview, heights = native(tile)
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    small = cv2.resize(gray, (round(w * g), round(h * g)), interpolation=cv2.INTER_AREA)
    coarse = cv2.matchTemplate(overview, small, cv2.TM_CCOEFF_NORMED)
    _, _, _, xy = cv2.minMaxLoc(coarse)
    lo = np.maximum(0, np.array(xy) - 3)
    # Restore the photo's fractional metre registration on its own native ground grid.
    lo = np.floor(lo / g) * g
    with rasterio.open(original) as ds:
        window = Window(*(lo * 10), (w + int(6 / g)) * g * 10, (h + int(6 / g)) * g * 10)
        area = np.moveaxis(
            ds.read(
                (1, 2, 3),
                window=window,
                out_shape=(3, h + int(6 / g), w + int(6 / g)),
                resampling=Resampling.average,
                boundless=True,
            ),
            0,
            2,
        )
    fine = cv2.matchTemplate(cv2.cvtColor(area, cv2.COLOR_RGB2GRAY), gray, cv2.TM_CCOEFF_NORMED)
    _, fitness, _, ij = cv2.minMaxLoc(fine)
    if fitness < 0.93:
        return None, float(fitness)
    photo_start = lo + np.array(ij) * g
    left = np.floor(photo_start / 0.5).astype(int) - 4
    right = np.ceil((photo_start + np.array([w, h]) * g) / 0.5).astype(int) + 4
    left = np.maximum(left, 0)
    right = np.minimum(right, 2000)
    origin = (photo_start + g / 2) / 0.5 - 0.5 - left
    return (heights[left[1] : right[1], left[0] : right[0]], origin), float(fitness)


def register(job):
    part, folder, row = job
    cv2.setNumThreads(1)
    dest = WORK / "laser-crops" / (row["id"] + ".npz")
    if dest.exists():
        return
    image = folder / (row["id"] + ".png")
    if digest(image) != row["photo"]:
        raise ValueError("The original aerial changed")
    with Image.open(image) as im:
        found, quality = locate(im.convert("RGB"), row["g"], row["tile"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    h, origin = found if found is not None else (np.empty((0, 0)), np.zeros(2))
    np.savez_compressed(dest, h=h, origin=origin, quality=quality, g=row["g"], photo=row["photo"])


def register_all(confirmation=False):
    work = sorted(
        [*roster("train"), *roster("validation"), *jobs()], key=lambda job: job[2]["tile"]
    )
    if confirmation:
        work = sorted(jobs(True), key=lambda job: job[2]["tile"])
    with ProcessPoolExecutor(max_workers=7) as pool:
        for i, _ in enumerate(pool.map(register, work, chunksize=12), 1):
            if i % 250 == 0:
                print(i, len(work), flush=True)


if __name__ == "__main__":
    import sys

    if "register" in sys.argv[1:]:
        register_all("--confirmation" in sys.argv)
    else:
        acquire_all("--confirmation" in sys.argv)
