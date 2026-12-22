"""Reserve a further panel in separate Christchurch neighbourhoods without opening models or references."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import rasterio
from shapely.geometry import box
from shapely.ops import unary_union

from ..scene_training import atomic_json
from . import reserve_weak_ridge_roofs as src
from . import teacher_elevation, teacher_sources
from . import train_fold_retrace as nz
from . import weak_ridge_heights as historical
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import compressed, saved

MANIFEST = src.MANIFEST.with_name("christchurch-ridge-confirmation-v20-1.json")
SHAPES = MANIFEST.with_suffix(".geojson.gz")
TILES = src.WORK / "new-confirmation-tiles"
URL = "https://nz-imagery.s3.ap-southeast-2.amazonaws.com/canterbury/christchurch_2025_0.075m/rgb/2193/"
SIZE = 64


def order(key):
    return hashlib.sha256(("separate-stepped-roof-confirmation-v1/" + key).encode()).digest()


def download(name):
    TILES.mkdir(parents=True, exist_ok=True)
    meta = TILES / (name + ".json")
    if not meta.exists():
        with urlopen(URL + name + ".json", timeout=30) as response:
            import json

            atomic_json(meta, json.load(response))
    asset = read(meta)["assets"]["visual"]
    sha = teacher_sources.multihash_sha256(asset["file:checksum"])
    if not sha or Path(asset["href"]).name != name + ".tiff":
        raise ValueError("Unexpected LINZ source tile")
    dest = TILES / (name + ".tiff")
    if not dest.is_file() or digest(dest) != sha:
        with NamedTemporaryFile(dir=TILES, suffix=".download", delete=False) as f:
            tmp = Path(f.name)
        try:
            _, _, got = teacher_elevation._download(URL + dest.name, tmp)
            if got != sha:
                raise ValueError("Source imagery checksum mismatch")
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    return dest, sha


def neighbours(blocked, elevation, *, radius=4, separation=250):
    cached = sorted((nz.IMAGERY / "tiles").glob("*.tiff"))
    origins = {}
    known = {p.stem for p in cached}
    nearby = set()
    for p in cached:
        sheet, _, row, col = teacher_sources.parse_tile_name(p.stem)
        if sheet not in origins:
            with rasterio.open(p) as d:
                origins[sheet] = teacher_sources.sheet_origin_from_tile(
                    p.stem, d.bounds.left, d.bounds.top
                )
        for i in range(-radius, radius + 1):
            for j in range(-radius, radius + 1):
                if 1 <= row + i <= 100 and 1 <= col + j <= 100:
                    nearby.add(f"{sheet}_500_{row + i:03d}{col + j:03d}")
    # Read tile names only. These metadata identify which adjacent sheets were flown.
    from json import load

    with urlopen(URL + "collection.json", timeout=90) as response:
        offered = {Path(x["href"]).stem for x in load(response)["links"] if x.get("rel") == "item"}
    selected = []
    for name in sorted((nearby & offered) - known, key=order):
        bounds = box(*teacher_sources.tile_bounds(name, origins))
        if (
            elevation.covers(bounds.buffer(4))
            and not bounds.intersects(blocked)
            and (
                separation is None
                or all(bounds.distance(previous) > separation for _, previous in selected)
            )
        ):
            selected.append((name, bounds))
    return selected


def reserve():
    if MANIFEST.is_file():
        if digest(SHAPES) != read(MANIFEST)["shapesSha256"]:
            raise ValueError("Further confirmation roster changed")
        return
    first = saved(src.SHAPES)
    excluded = unary_union([src.prior_extent(), *(box(*r["bounds"]) for r in first)]).buffer(250)
    height_boundaries = unary_union(
        [box(*row["bounds"]) for row in read(historical.HEIGHTS)["assets"] if row["role"] == "dsm"]
    )
    choices = neighbours(excluded, height_boundaries)
    seen = {r["id"] for r in first}
    rows, sources = [], {}
    # Take at most four footprint-selected roofs per independent tile until 64 are reserved.
    # The order of tiles and buildings is independent of height measurements and imagery.
    with ThreadPoolExecutor(6) as pool:
        for i in range(0, len(choices), 6):
            names = [n for n, _ in choices[i : i + 6]]
            for (path, sha), (_, bound) in zip(
                pool.map(download, names), choices[i : i + 6], strict=True
            ):
                with rasterio.open(path) as d:
                    if d.crs.to_epsg() != 2193 or not np.allclose(
                        d.bounds, bound.bounds, rtol=0, atol=0.002
                    ):
                        raise ValueError("Unregistered source tile")
                found = src.properties(path, src.inventory(path), height_boundaries, excluded, seen)
                new = sorted(found, key=lambda r: order(r["id"]))[: min(4, SIZE - len(rows))]
                for row in new:
                    row.update(split="confirmation", cluster=path.stem)
                if new:
                    sources[path.name] = sha
                    rows.extend(new)
            print(
                "Reservation",
                len(rows),
                "roofs across",
                len(sources),
                "independent areas",
                flush=True,
            )
            if len(rows) == SIZE:
                break
    if len(rows) != SIZE:
        raise ValueError(f"Only {len(rows)} further roofs fit the independent-area rule")
    compressed(SHAPES, sorted(rows, key=lambda r: r["id"]))
    atomic_json(
        MANIFEST,
        dict(
            firstReservation=digest(src.MANIFEST),
            shapesSha256=digest(SHAPES),
            roofs=len(rows),
            areas=len(sources),
            minimumSeparationM=250,
            imagery=sources,
        ),
    )


@cache
def registered_path(name, sha):
    path = TILES / name
    if not path.is_file():
        path, _ = download(path.stem)
    if digest(path) != sha:
        raise ValueError("Further confirmation image changed")
    return path


def images():
    registry = read(MANIFEST)
    if registry["firstReservation"] != digest(src.MANIFEST) or registry["shapesSha256"] != digest(
        SHAPES
    ):
        raise ValueError("The independent roster changed")
    for row in saved(SHAPES):
        path = registered_path(row["tile"], registry["imagery"][row["tile"]])
        yield row, src.crop_photo(path, row)


if __name__ == "__main__":
    reserve()
