"""Reserve a second entire survey sheet for the more conservative v42.1 release."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from . import bend_valley_roster as previous
from .prepare_parallel_folds import compressed, saved

WORK = Path(".run/roof-bend-guard-v42-1")
OUT = Path("docs/mooroolbark-residential/ridge-bends-valleys-v42-1")
FRESH = "guard-confirmation"
TILES = (
    "2620-1203",
    "2620-1204",
    "2621-1203",
    "2621-1204",
    "2622-1203",
    "2622-1204",
    "2623-1203",
    "2623-1204",
)
SHEET = "1168-11"


@contextmanager
def fresh_config():
    state = previous.OUT, previous.WORK, previous.TILES, previous.SHEET, previous.FRESH
    previous.OUT, previous.WORK, previous.TILES, previous.SHEET, previous.FRESH = (
        OUT,
        WORK,
        TILES,
        SHEET,
        FRESH,
    )
    try:
        yield
    finally:
        previous.OUT, previous.WORK, previous.TILES, previous.SHEET, previous.FRESH = state


@contextmanager
def context(a):
    if a == FRESH:
        with fresh_config(), previous.context(FRESH) as key:
            yield key
    else:
        with previous.context(a) as key:
            yield key


def reserve():
    with fresh_config():
        previous.reserve()
    ids = {r["id"] for r in saved(previous.OUT / "drawings.json.gz")}
    blocks = saved(OUT / "footprints.json.gz")
    # Balance the panel across tiles. If a rural tile is sparse fill from
    # the others in their pre-randomised order, using only footprint IDs.
    out = {t: [] for t in TILES}
    for i in range(24):
        for t in TILES:
            if i < len(blocks[t]) and sum(map(len, out.values())) < 96:
                out[t].append(blocks[t][i])
    chosen = [r["id"] for rows in out.values() for r in rows]
    if len(chosen) != 96 or ids & set(chosen):
        raise ValueError("Second fresh panel is incomplete or previously tested")
    compressed(OUT / "footprints.json.gz", out)
    print("Reserved", len(chosen), {t: len(rs) for t, rs in out.items()}, flush=True)


def parent(tile):
    with fresh_config():
        previous.baseline(tile)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "baseline"))
    args = p.parse_args()
    if args.stage == "reserve":
        reserve()
    else:
        with ProcessPoolExecutor(6, initializer=previous.init) as pool:
            list(pool.map(parent, TILES))
