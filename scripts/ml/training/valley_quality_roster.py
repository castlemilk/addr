"""Reserve three more geographic tiles for the photo-only valley quality check."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

from . import valley_face_cut_roster as first
from .prepare_parallel_folds import saved

OUT, WORK = first.OUT / "quality", first.WORK / "quality"
TILES = ("2620-1200", "2621-1200", "2622-1200")
PANEL = "quality-confirmation"


@contextmanager
def configuration():
    orig = (first.OUT, first.WORK, first.TILES)
    first.OUT, first.WORK, first.TILES = OUT, WORK, TILES
    try:
        yield
    finally:
        first.OUT, first.WORK, first.TILES = orig


def reserve():
    for path in first.OUT.parent.rglob("*.json"):
        if path.is_relative_to(OUT) or not (
            path.name.endswith("source.json") or path.name == "bern.json"
        ):
            continue
        if set(TILES) & set(json.loads(path.read_bytes()).get("tiles", {})):
            raise ValueError("A confirmation tile already appears in " + str(path))
    with configuration(), first.context(first.PANEL) as key:
        first.roster.prior.roster.source.reserve_swiss(
            folder=WORK / key,
            manifest=OUT / "source.json",
            shapes=OUT / "footprints.json.gz",
            tiles=TILES,
            sheet=first.SHEET,
            per_tile=22,
            seed="valley-face-quality-confirmation/",
        )
    prior = {
        r["id"]
        for r in saved(first.last.OUT / "drawings.json.gz") + saved(first.OUT / "drawings.json.gz")
    }
    dev, cal = first.data.fit.sources()
    selected = [r["id"] for tile in saved(OUT / "footprints.json.gz").values() for r in tile]
    if not selected or len(selected) != len(set(selected)) or set(selected) & (prior | dev | cal):
        raise ValueError("Invalid or reused confirmation building")
    print("Reserved", len(selected), "additional roofs", flush=True)


def parents(tile):
    with configuration():
        first.parents(tile)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "parents"))
    args = p.parse_args()
    if args.stage == "reserve":
        reserve()
    else:
        with ProcessPoolExecutor(
            3, initializer=first.data.fit.layout.first.old.run.train.dev.init
        ) as pool:
            list(pool.map(parents, TILES))
