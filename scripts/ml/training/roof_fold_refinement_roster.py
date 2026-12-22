"""Reserve independent roof footprints, original photos and registered heights for the v46 test."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import repeat
from pathlib import Path

from . import evaluate_roof_junction_completion as previous
from .prepare_parallel_folds import saved

OUT = Path("docs/mooroolbark-residential/roof-fold-refinement-v46")
WORK = Path(".run/roof-fold-refinement-v46")
registry = previous.roster.prior
PANELS = {
    key: registry.Sheet(sheet, tuple(f"{x}-{y}" for x in xs for y in ys), OUT / key, WORK / key)
    for key, sheet, xs, ys in (
        ("north", "1167-22", (2616, 2617, 2618), (1203, 1204, 1205)),
        ("east", "1168-31", (2620, 2621, 2622), (1197, 1198, 1199)),
    )
}


@contextmanager
def area(panel):
    with previous.roster.registered_sheet():
        if panel not in PANELS:
            with registry.area(panel) as key:
                yield key
            return
        cfg = PANELS[panel]
        registry.SHEETS[panel] = cfg
        try:
            with registry.area(panel) as key:
                yield key
        finally:
            del registry.SHEETS[panel]


def baselines(panel, tile):
    cfg = PANELS[panel]
    with previous.roster.registered_sheet():
        registry.SHEETS[panel] = cfg
        try:
            registry.baseline(panel, tile)
            previous.old.baseline_rows((panel, tile))
        finally:
            del registry.SHEETS[panel]


def setup(panel, stage):
    cfg = PANELS[panel]
    cfg.out.mkdir(parents=True, exist_ok=True)
    cfg.work.mkdir(parents=True, exist_ok=True)
    with previous.roster.registered_sheet():
        registry.SHEETS[panel] = cfg
        try:
            if stage == "reserve":
                registry.reserve(panel)
                train = json.loads((previous.OUT / "training.json").read_bytes())
                known = {r["id"] for r in saved(previous.OUT / "drawings.json.gz")}
                known.update(train["trainingIds"] + train["calibrationIds"])
                if known.intersection(registry.ids(panel)):
                    raise ValueError("Reserved roof already used for training or evaluation")
            elif stage == "heights":
                with registry.registration(panel):
                    registry.previous.heights()
        finally:
            del registry.SHEETS[panel]
    if stage == "baseline":
        with ProcessPoolExecutor(5, initializer=registry.previous.earlier.init) as pool:
            list(pool.map(baselines, repeat(panel), cfg.tiles))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "heights", "baseline"))
    p.add_argument("panel", choices=PANELS)
    args = p.parse_args()
    setup(args.panel, args.stage)
