"""Reserve the second independent area for the length-calibrated valley model."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from ..scene_training import atomic_json
from . import simple_valley_roster as earlier
from .prepare_parallel_folds import compressed, saved

OUT = Path("docs/mooroolbark-residential/gable-valley-length-v43-1")
WORK = Path(".run/gable-valley-length-v43-1")
FRESH = "gable-length-confirmation"
TILES = tuple(f"{x}-{y}" for x in (2629, 2630, 2631, 2632) for y in (1200, 1201, 1202))
SHEET = "1168-23"


@contextmanager
def registration():
    state = earlier.OUT, earlier.WORK, earlier.TILES, earlier.SHEET, earlier.FRESH
    earlier.OUT, earlier.WORK, earlier.TILES, earlier.SHEET, earlier.FRESH = (
        OUT,
        WORK,
        TILES,
        SHEET,
        FRESH,
    )
    try:
        yield
    finally:
        earlier.OUT, earlier.WORK, earlier.TILES, earlier.SHEET, earlier.FRESH = state


@contextmanager
def area(a):
    if a != FRESH:
        with earlier.area(a) as k:
            yield k
        return
    with registration(), earlier.area(a) as k:
        yield k


def reserve():
    seen = set()
    for p in OUT.parent.rglob("*source.json"):
        if OUT in p.parents:
            continue
        doc = json.loads(p.read_bytes())
        if SHEET in doc.get("buildings", {}).get("url", "") or set(TILES) & set(
            doc.get("tiles", {})
        ):
            raise ValueError("Survey overlaps a registered sheet")
    with area(FRESH) as key:
        raw = WORK / "all-footprints.json.gz"
        earlier.last.previous.frames.roster.prior.roster.source.reserve_swiss(
            folder=WORK / key,
            manifest=OUT / "source.json",
            shapes=raw,
            tiles=TILES,
            sheet=SHEET,
            per_tile=36,
            seed="gable-length-v43.1",
        )
    groups = saved(raw)
    out = {t: [] for t in TILES}
    for i in range(36):
        for t in TILES:
            if i < len(groups[t]) and sum(map(len, out.values())) < 96:
                out[t].append(groups[t][i])
    old = {r["id"] for r in saved(earlier.OUT / "drawings.json.gz")}
    train = json.loads((earlier.OUT / "training.json").read_bytes())
    for group in out.values():
        for r in group:
            if (
                r["id"] in seen
                or r["id"] in old
                or r["id"] in train["trainingIds"] + train["validationIds"]
            ):
                raise ValueError("Repeated physical roof")
            seen.add(r["id"])
    dst = OUT / "footprints.json.gz"
    if dst.exists() and saved(dst) != out:
        raise ValueError("Fresh footprint roster changed")
    compressed(dst, out)
    with area(FRESH) as key:
        ext = {t: earlier.world_bounds(WORK / key, t) for t in TILES}
    compressed(
        OUT / "footprint-registration.json.gz",
        {t: {r["id"]: ext[t][r["id"]] for r in out[t]} for t in TILES},
    )
    print(len(seen), "fresh roofs", flush=True)


def heights():
    with ThreadPoolExecutor(6) as pool:
        records = dict(pool.map(earlier.laser.acquire, TILES))
    atomic_json(
        OUT / "height-sources.json",
        dict(product="swissSURFACE3D Raster", year=2023, crs="EPSG:2056", tiles=records),
    )


def baseline(t):
    with registration():
        earlier.baseline(t)


def tile_surface(a, t):
    if a == FRESH:
        with registration():
            return earlier.tile_surface(t)
    return earlier.tile_surface(t)


def jobs():
    return earlier.jobs() + [(FRESH, t) for t in TILES if saved(OUT / "footprints.json.gz")[t]]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["reserve", "heights", "baseline"])
    args = p.parse_args()
    earlier.init()
    if args.stage == "reserve":
        reserve()
    elif args.stage == "heights":
        heights()
    else:
        with ProcessPoolExecutor(6, initializer=earlier.init) as pool:
            list(pool.map(baseline, TILES))
