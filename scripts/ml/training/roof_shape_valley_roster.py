"""Reserve a final uninspected roof sheet for valley-preserving shape selection."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from unittest.mock import patch

from ..scene_training import atomic_json
from . import evaluate_roof_shapes as previous
from .prepare_parallel_folds import saved

roster = previous.roster
OUT = roster.OUT / "valley-check"
WORK = roster.WORK / "valley-check"
AREA = "shape-valley-confirmation"
SHEET = roster.registry.registry.Sheet(
    "1168-42", tuple(f"{x}-{y}" for x in (2634, 2635, 2636) for y in (1197, 1198, 1199)), OUT, WORK
)


@contextmanager
def register():
    with patch.dict(roster.SHEETS, {AREA: SHEET}):
        yield


def active_tiles():
    return [tile for tile, buildings in saved(OUT / "footprints.json.gz").items() if buildings]


def reserve():
    if not (OUT / "footprints.json.gz").is_file():
        with register(), patch.dict(roster.registry.PANELS, {AREA: SHEET}):
            roster.registry.setup(AREA, "reserve")
    # Some tiles cover water. Acquire laser rasters for every tile carrying a reserved building.
    with ThreadPoolExecutor(5) as pool:
        records = dict(pool.map(previous.data.laser.acquire, active_tiles()))
    atomic_json(
        OUT / "height-sources.json",
        dict(product="swissSURFACE3D Raster", year=2023, crs="EPSG:2056", tiles=records),
    )
    seen = {r["id"] for r in saved(previous.OUT / "drawings.json.gz")}
    training = json.loads((previous.OUT / "training.json").read_bytes())
    seen.update(training["trainingIds"] + training["calibrationIds"])
    ids = [r["id"] for group in saved(OUT / "footprints.json.gz").values() for r in group]
    if len(ids) != len(set(ids)) or set(ids) & seen:
        raise ValueError("Valley confirmation overlaps a prior roof")


if __name__ == "__main__":
    reserve()
