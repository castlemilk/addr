"""Reserve new building IDs and independent raster inputs before evaluating simple roof geometry."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import rasterio
from shapely.geometry import Polygon

from ..scene_training import atomic_json
from . import bend_guard_roster as last
from . import bend_valley_development as dev
from . import evaluate_bend_valley_guard as previous
from . import laser_valley_data as laser
from .prepare_parallel_folds import compressed, saved

OUT = Path("docs/mooroolbark-residential/simple-roof-valleys-v43")
WORK = Path(".run/simple-roof-valleys-v43")
SHEET = "1168-21"
FRESH = "plain-roof-confirmation"
TILES = tuple(f"{x}-{y}" for x in (2629, 2630, 2631, 2632) for y in (1203, 1204))
init = last.previous.init


@contextmanager
def area(a):
    if a != FRESH:
        with last.context(a) as key:
            yield key
        return
    # The older frame reader handles one registered footprint sheet per process.
    state = last.OUT, last.WORK, last.TILES, last.SHEET, last.FRESH
    last.OUT, last.WORK, last.TILES, last.SHEET, last.FRESH = OUT, WORK, TILES, SHEET, FRESH
    try:
        with last.context(FRESH) as key:
            # A raw triangulated hole can repeat its closing vertex. Feed the scorer
            # the exact signed footprint encoding after verifying zero-tolerance equality.
            first = previous.first
            original = first.references

            def registered_references(area_key, tile):
                records = {r["id"]: r for r in saved(OUT / "footprints.json.gz")[tile]}
                for uid, image, raw, g, marks, complete, grid in original(area_key, tile):
                    r = records[uid]
                    footprint = Polygon(r["ring"], r["holes"])
                    if g != r["g"] or not footprint.equals_exact(raw, 0, normalize=True):
                        raise ValueError("Fresh survey and frozen footprint vertices differ")
                    yield uid, image, footprint, g, marks, complete, grid

            first.references = registered_references
            try:
                yield key
            finally:
                first.references = original
    finally:
        last.OUT, last.WORK, last.TILES, last.SHEET, last.FRESH = state


def reserve():
    for p in OUT.parent.rglob("*source.json"):
        if p.is_relative_to(OUT):
            continue
        d = json.loads(p.read_bytes())
        if SHEET in d.get("buildings", {}).get("url", "") or set(TILES) & set(d.get("tiles", {})):
            raise ValueError(f"Test sheet previously used in {p}")
    with area(FRESH) as key:
        last.previous.frames.roster.prior.roster.source.reserve_swiss(
            folder=WORK / key,
            manifest=OUT / "source.json",
            shapes=OUT / "footprints.json.gz",
            tiles=TILES,
            sheet=SHEET,
            per_tile=24,
            seed="simple-roof-43",
        )
    shapes = saved(OUT / "footprints.json.gz")
    out = {t: [] for t in TILES}
    for i in range(24):
        for t in TILES:
            if i < len(shapes[t]) and sum(map(len, out.values())) < 96:
                out[t].append(shapes[t][i])
    fresh = {r["id"] for b in out.values() for r in b}
    previous_ids = {r["id"] for r in saved(previous.OUT / "drawings.json.gz")}
    fitting = json.loads((previous.OUT / "training.json").read_bytes())
    if len(fresh) != 96 or fresh & (
        previous_ids | set(fitting["trainingIds"] + fitting["validationIds"])
    ):
        raise ValueError("Bad test split")
    compressed(OUT / "footprints.json.gz", out)
    print("Reserved", len(fresh), "buildings independently", flush=True)


def baseline(tile):
    # Reuse the identical signed v41/v40 inference on new photos.
    src = last.previous
    state = src.OUT, src.WORK, src.TILES, src.SHEET, src.FRESH
    src.OUT, src.WORK, src.TILES, src.SHEET, src.FRESH = OUT, WORK, TILES, SHEET, FRESH
    try:
        src.baseline(tile)
    finally:
        src.OUT, src.WORK, src.TILES, src.SHEET, src.FRESH = state


def jobs():
    return previous.jobs() + [(FRESH, t) for t in TILES]


def acquire_heights():
    tiles = sorted({t for a, t in jobs() if a != "human"} | {j[1] for j in dev.batches()})
    with ThreadPoolExecutor(7) as pool:
        records = dict(pool.map(laser.acquire, tiles))
    manifest = dict(product="swissSURFACE3D Raster", year=2023, crs="EPSG:2056", tiles=records)
    target = OUT / "height-sources.json"
    if target.exists() and json.loads(target.read_bytes()) != manifest:
        raise ValueError("Height sources changed")
    atomic_json(target, manifest)
    print("Verified", len(tiles), "independent laser tiles", flush=True)


def world_bounds(folder, tile):
    # Only geographic XY extrema of the input building footprint cross the inference boundary.
    path = folder / (tile + ".roofs.json")
    bounds = {}
    for uid, rings in json.loads(path.read_bytes()):
        xy = np.asarray(rings)[:, :, :2].reshape(-1, 2)
        bounds[uid] = [
            float(xy[:, 0].min()),
            float(1000 - xy[:, 1].max()),
            float(xy[:, 0].max()),
            float(1000 - xy[:, 1].min()),
        ]
    return bounds


def build_ties():
    groups = {}
    for a, t in jobs():
        if a == "human":
            continue
        with area(a) as key:
            folder, _, footprints = previous.first.roster.files(key)
            ids = {r["id"] for r in saved(footprints)[t]}
            xy = world_bounds(folder, t)
            groups.setdefault(t, {}).update({u: xy[u] for u in ids})
    for a, t, _, ids in dev.batches():
        if a == "calibration":
            folder, _ = laser.data.old.run.old.prior.data.labels.crests.bern_sets()[t]
        else:
            folder, _, _ = laser.files(a)
        if t not in groups or not set(ids) <= set(groups[t]):
            xy = world_bounds(folder, t)
            groups.setdefault(t, {}).update({u: xy[u] for u in ids})
    compressed(
        OUT / "footprint-registration.json.gz",
        {k: dict(sorted(v.items())) for k, v in sorted(groups.items())},
    )
    print("Registered footprint extrema only", sum(map(len, groups.values())), flush=True)


def tile_surface(t):
    spec = json.loads((OUT / "height-sources.json").read_bytes())["tiles"][t]
    path = laser.WORK / "heights" / (t + ".tif")
    if dev.model.DIGEST(path) != spec["sha256"]:
        raise ValueError("Wrong laser raster")
    with rasterio.open(path) as ds:
        z = ds.read(1, masked=True).astype("float32").filled(np.nan)
        cell = ds.res[0]
    return z, cell, spec, saved(OUT / "footprint-registration.json.gz")[t]


def surface(tile, uid, roof, g):
    z, cell, spec, extents = tile
    return (
        z,
        laser.grid_origin(extents[uid], roof, g, cell),
        cell,
        dict(source="swissSURFACE3D Raster 2023", heightSha256=spec["sha256"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "baseline", "heights", "ties"))
    args = p.parse_args()
    if args.stage == "reserve":
        reserve()
    elif args.stage == "heights":
        acquire_heights()
    elif args.stage == "ties":
        build_ties()
    else:
        with ProcessPoolExecutor(6, initializer=init) as pool:
            list(pool.map(baseline, TILES))
