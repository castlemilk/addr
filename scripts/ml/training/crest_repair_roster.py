"""Reserve new photographs and unlabelled footprints from a different Swiss survey sheet."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from . import evaluate_roof_joint_topology as previous
from .prepare_parallel_folds import saved

OUT = Path("docs/mooroolbark-residential/roof-crest-repair-v41")
WORK = Path(".run/roof-crest-repair-v41")
SHEET = "1168-14"
FRESH = "crest-confirmation"
TILES = ("2625-1200", "2626-1200", "2627-1200", "2627-1201")
frames = previous.roster.frames


@contextmanager
def context(area):
    if area != FRESH:
        with previous.roster.context(area) as key:
            yield key
        return
    state = frames.OUT, frames.WORK, frames.TILES
    frames.OUT, frames.WORK, frames.TILES = OUT, WORK, TILES
    try:
        with frames.context(frames.PANEL) as key:
            yield key
    finally:
        frames.OUT, frames.WORK, frames.TILES = state


def reserve():
    for path in OUT.parent.rglob("*.json"):
        if path.is_relative_to(OUT) or not (
            path.name.endswith("source.json") or path.name == "bern.json"
        ):
            continue
        d = json.loads(path.read_bytes())
        if set(TILES) & set(d.get("tiles", {})) or SHEET in d.get("buildings", {}).get("url", ""):
            raise ValueError(f"Survey tile or sheet previously reserved in {path}")
    with context(FRESH) as key:
        frames.roster.prior.roster.source.reserve_swiss(
            folder=WORK / key,
            manifest=OUT / "source.json",
            shapes=OUT / "footprints.json.gz",
            tiles=TILES,
            sheet=SHEET,
            per_tile=24,
            seed="crest-repair-v41",
        )
    ids = [r["id"] for tile in saved(OUT / "footprints.json.gz").values() for r in tile]
    past = {r["id"] for r in saved(previous.OUT / "drawings.json.gz")}
    fitting = json.loads((previous.OUT / "training.json").read_bytes())
    if (
        len(set(ids)) != len(ids)
        or not ids
        or set(ids) & (past | set(fitting["trainingIds"] + fitting["validationIds"]))
    ):
        raise ValueError("Missing, repeated or previously studied roof")


def parents(tile):
    state = frames.OUT, frames.WORK, frames.TILES
    frames.OUT, frames.WORK, frames.TILES = OUT, WORK, TILES
    try:
        frames.parents(tile)
    finally:
        frames.OUT, frames.WORK, frames.TILES = state


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "parents"))
    if p.parse_args().stage == "reserve":
        reserve()
    else:
        with ProcessPoolExecutor(4, initializer=previous.first.old.run.train.dev.init) as pool:
            list(pool.map(parents, TILES))
