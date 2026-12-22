"""Reserve a separate survey sheet by footprint before evaluating the hipped layout model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from . import continuous_valley_roster as prior
from . import evaluate_continuous_valleys as previous
from .prepare_parallel_folds import saved

OUT = Path("docs/mooroolbark-residential/roof-junction-completion-v45")
WORK = Path(".run/roof-junction-completion-v45")
FRESH = "hipped-layout-confirmation"
SHEET = prior.Sheet(
    "1167-21", tuple(f"{x}-{y}" for x in (2612, 2613, 2614) for y in (1203, 1204, 1205)), OUT, WORK
)


@contextmanager
def registered_sheet():
    if FRESH in prior.SHEETS:
        yield
        return
    prior.SHEETS[FRESH] = SHEET
    try:
        yield
    finally:
        del prior.SHEETS[FRESH]


@contextmanager
def area(panel):
    with registered_sheet(), prior.area(panel) as key:
        yield key


def prepare(tile):
    with registered_sheet():
        prior.baseline(FRESH, tile)
        previous.baseline_rows((FRESH, tile))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "heights", "baseline"))
    stage = p.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with registered_sheet():
        if stage == "reserve":
            prior.reserve(FRESH)
            occupied = {r["id"] for r in saved(prior.OUT / "drawings.json.gz")}
            if occupied.intersection(prior.ids(FRESH)):
                raise ValueError("An earlier test roof was reserved twice")
        elif stage == "heights":
            with prior.registration(FRESH):
                prior.previous.heights()
        else:
            with ProcessPoolExecutor(5, initializer=prior.previous.earlier.init) as pool:
                list(pool.map(prepare, SHEET.tiles))
