"""Reserve a geographically separate roof sheet for whole-roof geometry comparisons."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio

from .. import measured_valley_branches as measured
from .. import missing_valley_release as aerial
from ..scene_training import atomic_json
from . import evaluate_measured_valleys as previous
from .prepare_parallel_folds import compressed, saved

prior = previous.data
OUT = Path("docs/mooroolbark-residential/roof-plane-network-v38")
WORK = Path(".run/roof-plane-network-v38")
FRESH = "unseen"
SHEET = "1167-24"
TILES = tuple(f"{x}-{y}" for x in (2616, 2617, 2618) for y in (1200, 1201, 1202))
MANIFEST, SHAPES, HEIGHTS = OUT / "source.json", OUT / "footprints.json.gz", OUT / "heights.json"
TRAIN = ("scorer", "scorer-west")
PANELS = ("human", "confirmation", "fresh", prior.AREA, FRESH)


def reserve():
    OUT.mkdir(parents=True, exist_ok=True)
    for path in OUT.parent.rglob("*.json"):
        if path.is_relative_to(OUT) or (
            path.name not in ("source.json", "bern.json") and not path.name.endswith("-source.json")
        ):
            continue
        m = json.loads(path.read_bytes())
        if SHEET in m.get("buildings", {}).get("url", "") or set(TILES) & set(m.get("tiles", {})):
            raise ValueError(f"Fresh area overlaps {path}")
    prior.roster.source.reserve_swiss(
        folder=WORK / FRESH,
        manifest=MANIFEST,
        shapes=SHAPES,
        tiles=TILES,
        sheet=SHEET,
        per_tile=62,
        seed="roof-plane-geometry/v38",
    )
    selected = [q["id"] for group in saved(SHAPES).values() for q in group]
    known = {u for _, u in previous.drawings()} | {u for _, u in prior.roster.previous.drawings()}
    for file, key in (
        (prior.roster.OUT / "detector-fit.json", "trainingIds"),
        (prior.OUT / "fit.json", "ids"),
        (prior.OUT / "calibration.json", "ids"),
    ):
        known.update(json.loads(file.read_bytes())[key])
    if not selected or len(set(selected)) != len(selected) or set(selected) & known:
        raise ValueError("Fresh physical buildings overlap earlier work")
    print("Reserved", len(selected), "new roofs", flush=True)


def acquire():
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        rows = dict(pool.map(prior.acquire, TILES))
    doc = dict(product="swissSURFACE3D Raster", attribution="© swisstopo", tiles=rows)
    if HEIGHTS.exists() and json.loads(HEIGHTS.read_bytes()) != doc:
        raise ValueError("Height raster changed")
    atomic_json(HEIGHTS, doc)


def files(area):
    return (WORK / FRESH, MANIFEST, SHAPES) if area == FRESH else prior.files(area)


def jobs(area):
    return [(area, t) for t in TILES if saved(SHAPES)[t]] if area == FRESH else prior.jobs(area)


def frames(area, t):
    if area == FRESH:
        yield from prior.roster.source.frames(
            "Bern", t, folder=WORK / FRESH, manifest=MANIFEST, swiss_shapes=SHAPES
        )
    else:
        yield from prior.frames(area, t)


def surface(area, t):
    spec = json.loads((HEIGHTS if area == FRESH else prior.DSM).read_bytes())["tiles"][t]
    path = prior.WORK / "heights" / (t + ".tif")
    if previous.fit.DIGEST(path) != spec["sha256"]:
        raise ValueError("Unexpected elevation raster")
    with rasterio.open(path) as ds:
        height = ds.read(1, masked=True).filled(np.nan)
        cell = ds.res[0]
    if area == FRESH:
        # Use only the outer world extent of the identical 2D input footprint for registration.
        ties = {}
        for uid, parts in json.loads((WORK / FRESH / (t + ".roofs.json")).read_bytes()):
            xy = np.asarray([[point[:2] for point in p] for p in parts]).reshape(-1, 2)
            ties[uid] = (
                xy[:, 0].min(),
                1000 - xy[:, 1].max(),
                xy[:, 0].max(),
                1000 - xy[:, 1].min(),
            )
    else:
        ties = prior.footprint_ties(area, t)
    return height, cell, ties


def baseline(tile):
    height, cell, ties = surface(FRESH, tile)
    out = []
    for uid, im, roof, g in frames(FRESH, tile):
        raw, signed = prior.data.old.run.batch.previous(uid, im, roof, g)
        before = prior.data.baseline.first.baseline.compute(
            im, roof, g, raw, prior.data.old.run.options(uid, im, roof, g, raw, signed)
        )
        base, opts = prior.data.baseline.compute(im, roof, g, before, compare=True)
        points = [q["points"] for q in opts]
        old = measured.predict(
            base, roof, g, height, prior.grid_origin(ties[uid], roof, g, cell), cell, points
        )
        rgb = aerial.compute(im, roof, g, base, points)
        out.append(
            dict(
                id=uid,
                input=signed,
                measured=previous.old.compact(old),
                aerial=previous.old.compact(rgb),
            )
        )
    compressed(
        WORK / ("parent-" + tile + ".json.gz"),
        dict(
            parent=previous.fit.DIGEST(measured.CARD),
            aerial=previous.fit.DIGEST(aerial.CARD),
            rows=out,
        ),
    )
    print("Reproduced previous model", tile, len(out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "heights", "baseline"))
    a = p.parse_args()
    if a.stage == "reserve":
        reserve()
    elif a.stage == "heights":
        acquire()
    else:
        with ProcessPoolExecutor(6, initializer=previous.old.run.train.dev.init) as pool:
            list(pool.map(baseline, [t for _, t in jobs(FRESH)]))
