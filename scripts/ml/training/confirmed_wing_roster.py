"""Reserve a third survey sheet before calibrating corroboration of changed valleys."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from unittest.mock import patch

from ..scene_training import atomic_json
from . import evaluate_roof_wing_channels as first
from .prepare_parallel_folds import saved

OUT = first.OUT / "confirmation"
WORK = first.WORK / "confirmation"
AREA = "wing-confirmation"
SHEET = first.base.roster.registry.registry.Sheet(
    "1166-13", tuple(f"{x}-{y}" for x in (2585, 2586, 2587) for y in (1200, 1201, 1202)), OUT, WORK
)


@contextmanager
def registered():
    with patch.dict(first.roster.SHEETS, {AREA: SHEET}), first.roster.registered():
        yield


def reserve():
    if not (OUT / "footprints.json.gz").is_file():
        with registered(), patch.dict(first.base.roster.registry.PANELS, {AREA: SHEET}):
            first.base.roster.registry.setup(AREA, "reserve")
    exists = {r["id"] for r in saved(first.OUT / "drawings.json.gz")}
    fit = json.loads((first.OUT / "training.json").read_bytes())
    exists.update(fit["trainingIds"] + fit["calibrationIds"])
    ids = [r["id"] for rs in saved(OUT / "footprints.json.gz").values() for r in rs]
    if not ids or len(set(ids)) != len(ids) or set(ids) & exists:
        raise ValueError("Unseen confirmation has a repeated or missing roof")
    with ThreadPoolExecutor(4) as pool:
        heights = dict(pool.map(first.base.data.laser.acquire, first.roster.tiles(SHEET)))
    atomic_json(
        OUT / "height-sources.json",
        dict(product="swissSURFACE3D Raster", crs="EPSG:2056", tiles=heights),
    )
    print("Reserved", len(ids), "new roofs", flush=True)


def baseline(tile):
    with registered():
        first.base.baseline((AREA, tile))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "baseline"))
    if p.parse_args().stage == "reserve":
        reserve()
    else:
        with ProcessPoolExecutor(5, initializer=first.base.data.init) as pool:
            list(pool.map(baseline, first.roster.tiles(SHEET)))
