"""Reserve independent Swiss roof sheets using footprint IDs before scoring roof creases."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path

from . import gable_length_roster as previous
from .prepare_parallel_folds import saved

OUT = Path("docs/mooroolbark-residential/continuous-valleys-v44")
WORK = Path(".run/continuous-gable-valleys-v44")
FRESH = "continuous-valley-confirmation"
FINAL = "continuous-valley-final"


@dataclass(frozen=True)
class Sheet:
    code: str
    tiles: tuple
    out: Path
    work: Path


SHEETS = {
    FRESH: Sheet(
        "1168-22",
        tuple(f"{x}-{y}" for x in (2634, 2635, 2636) for y in (1203, 1204, 1205)),
        OUT,
        WORK,
    ),
    FINAL: Sheet(
        "1166-14",
        tuple(f"{x}-{y}" for x in (2590, 2591, 2592) for y in (1200, 1201, 1202)),
        OUT / "confirmation",
        WORK / "confirmation",
    ),
}


@contextmanager
def registration(panel):
    cfg = SHEETS[panel]
    state = previous.OUT, previous.WORK, previous.FRESH, previous.SHEET, previous.TILES
    previous.OUT, previous.WORK, previous.FRESH, previous.SHEET, previous.TILES = (
        cfg.out,
        cfg.work,
        panel,
        cfg.code,
        cfg.tiles,
    )
    try:
        yield
    finally:
        previous.OUT, previous.WORK, previous.FRESH, previous.SHEET, previous.TILES = state


@contextmanager
def area(panel):
    if panel in SHEETS:
        with registration(panel), previous.area(panel) as key:
            yield key
    else:
        with previous.area(panel) as key:
            yield key


def baseline(panel, tile):
    with registration(panel):
        previous.baseline(tile)


def ids(panel):
    return [
        r["id"] for rows in saved(SHEETS[panel].out / "footprints.json.gz").values() for r in rows
    ]


def reserve(panel):
    cfg = SHEETS[panel]
    for path in OUT.parent.rglob("*source.json"):
        if path == cfg.out / "source.json":
            continue
        doc = json.loads(path.read_bytes())
        if cfg.code in doc.get("buildings", {}).get("url", "") or set(cfg.tiles) & set(
            doc.get("tiles", {})
        ):
            raise ValueError(f"Sheet already reserved by {path}")
    occupied = {r["id"] for r in saved(previous.OUT / "drawings.json.gz")}
    for other, packet in SHEETS.items():
        if other != panel and (packet.out / "footprints.json.gz").is_file():
            occupied.update(ids(other))
    fitted = json.loads((previous.OUT / "training.json").read_bytes())
    occupied.update(fitted["trainingIds"] + fitted["validationIds"])
    with registration(panel):
        previous.reserve()
    fresh = ids(panel)
    if len(set(fresh)) != len(fresh) or occupied.intersection(fresh) or not fresh:
        raise ValueError("Physical roofs overlap training or earlier tests")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "heights", "baseline"))
    p.add_argument("--panel", choices=SHEETS, default=FRESH)
    args = p.parse_args()
    cfg = SHEETS[args.panel]
    cfg.out.mkdir(parents=True, exist_ok=True)
    cfg.work.mkdir(parents=True, exist_ok=True)
    previous.earlier.init()
    if args.stage == "reserve":
        reserve(args.panel)
    elif args.stage == "heights":
        with registration(args.panel):
            previous.heights()
    else:
        with ProcessPoolExecutor(5, initializer=previous.earlier.init) as workers:
            list(workers.map(baseline, repeat(args.panel), cfg.tiles))
