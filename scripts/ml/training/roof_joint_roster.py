"""Reserve untouched photographic inputs for joint roof-topology evaluation."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from . import evaluate_valley_face_quality as prior
from .prepare_parallel_folds import saved

OUT = Path("docs/mooroolbark-residential/roof-joint-topology-v40")
WORK = Path(".run/roof-joint-topology-v40")
TILES = ("2620-1202", "2621-1202", "2622-1202", "2623-1202")
FRESH = "joint-confirmation"
frames = prior.roster.first


@contextmanager
def fresh_config():
    previous = frames.OUT, frames.WORK, frames.TILES
    frames.OUT, frames.WORK, frames.TILES = OUT, WORK, TILES
    try:
        yield
    finally:
        frames.OUT, frames.WORK, frames.TILES = previous


@contextmanager
def context(area):
    if area == FRESH:
        with fresh_config(), frames.context(frames.PANEL) as key:
            yield key
    else:
        with prior.context(area) as key:
            yield key


def reserve():
    for path in OUT.parent.rglob("*.json"):
        if path.is_relative_to(OUT) or not (
            path.name.endswith("source.json") or path.name == "bern.json"
        ):
            continue
        if set(TILES) & set(json.loads(path.read_bytes()).get("tiles", {})):
            raise ValueError(f"Trial tile already appeared in {path}")
    with context(FRESH) as key:
        frames.roster.prior.roster.source.reserve_swiss(
            folder=WORK / key,
            manifest=OUT / "source.json",
            shapes=OUT / "footprints.json.gz",
            tiles=TILES,
            sheet=frames.SHEET,
            per_tile=24,
            seed="roof-joint-topology-v40",
        )
    selected = [q["id"] for tile in saved(OUT / "footprints.json.gz").values() for q in tile]
    past = {
        q["id"]
        for f in (prior.OUT / "drawings.json.gz", frames.last.OUT / "drawings.json.gz")
        for q in saved(f)
    }
    known = json.loads((frames.last.parent.OUT / "training.json").read_bytes())
    if (
        not selected
        or len(set(selected)) != len(selected)
        or set(selected) & (past | set(known["trainIds"] + known["validationIds"]))
    ):
        raise ValueError("Held-out roof already used")
    print("Reserved", len(selected), "new roofs", flush=True)


def parents(tile):
    with fresh_config():
        frames.parents(tile)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "parents"))
    if p.parse_args().stage == "reserve":
        reserve()
    else:
        with ProcessPoolExecutor(4, initializer=prior.before.first.old.run.train.dev.init) as pool:
            list(pool.map(parents, TILES))
