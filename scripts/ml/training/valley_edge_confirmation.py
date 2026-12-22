"""Reserve an additional untouched sheet for the higher-recall endpoint selector."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from . import valley_edge_roster as first
from .prepare_parallel_folds import saved

WORK, OUT = first.WORK / "confirmation", first.OUT / "coverage"
MANIFEST, SHAPES = OUT / "source.json", OUT / "inputs.json.gz"
TILES = tuple(f"{x}-{y}" for x in (2612, 2613, 2614) for y in (1194, 1195, 1196))
SHEET = "1167-43"


def reserve():
    manifests = [
        *(first.files(a)[1] for a in first.AREAS),
        first.prev.MANIFEST,
        *first.source.OUT.glob("*-source.json"),
        *first.source.run.OUT.glob("*-source.json"),
    ]
    for p in manifests:
        m = first.source.earlier.read(p)
        if set(TILES) & set(m["tiles"]) or SHEET in m["buildings"]["url"]:
            raise ValueError("Area was already opened")
    first.source.run.source.source.reserve_swiss(
        folder=WORK,
        manifest=MANIFEST,
        shapes=SHAPES,
        tiles=TILES,
        sheet=SHEET,
        per_tile=80,
        seed="valley-edge-junction-v36/coverage-confirmation",
    )
    first_ids = {
        r["id"] for a in first.AREAS for block in saved(first.files(a)[2]).values() for r in block
    }
    ids = [r["id"] for block in saved(SHAPES).values() for r in block]
    if len(ids) != len(set(ids)) or set(ids) & first_ids:
        raise ValueError("Repeated confirmation roof")


def frames(tile):
    yield from first.source.run.source.source.frames(
        "Bern", tile, folder=WORK, manifest=MANIFEST, swiss_shapes=SHAPES
    )


def warm(tile):
    for uid, im, roof, g in frames(tile):
        base, key = first.source.run.batch.previous(uid, im, roof, g)
        first.source.run.options(uid, im, roof, g, base, key)
    print(tile, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "warm"))
    a = p.parse_args()
    if a.stage == "reserve":
        reserve()
    else:
        with ProcessPoolExecutor(7, initializer=first.source.run.train.dev.init) as pool:
            list(pool.map(warm, TILES))
