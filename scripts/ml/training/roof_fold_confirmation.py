"""Reserve and prepare a third survey area for an independent aerial duplicate check."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import repeat
from unittest.mock import patch

from . import evaluate_roof_fold_refinement as experiment
from .prepare_parallel_folds import saved

registry = experiment.roster
OUT = experiment.OUT / "confirmation"
WORK = experiment.WORK / "confirmation"
AREA = "aerial-confirmation"
SHEET = registry.registry.Sheet(
    "1168-32", tuple(f"{x}-{y}" for x in (2625, 2626, 2627) for y in (1197, 1198, 1199)), OUT, WORK
)


@contextmanager
def sheet():
    with patch.dict(registry.PANELS, {AREA: SHEET}):
        yield


def prepare_tile(stage, t):
    with sheet():
        if stage == "baseline":
            registry.baselines(AREA, t)
        else:
            with patch.object(experiment, "WORK", WORK):
                experiment.draw((AREA, t))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "heights", "baseline", "previous"))
    stage = p.parse_args().stage
    if stage in ("reserve", "heights"):
        with sheet():
            registry.setup(AREA, stage)
        if stage == "reserve":
            before = {r["id"] for r in saved(experiment.OUT / "drawings.json.gz")}
            new = {r["id"] for rs in saved(OUT / "footprints.json.gz").values() for r in rs}
            if before & new or not new:
                raise ValueError("Independent confirmation overlaps an earlier roof")
    else:
        with ProcessPoolExecutor(5, initializer=registry.registry.previous.earlier.init) as pool:
            list(pool.map(prepare_tile, repeat(stage), SHEET.tiles))
