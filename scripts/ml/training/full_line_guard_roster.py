"""Reserve a third sheet solely for confirmation of the line-protection model."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from . import valley_span_roster as prior

OUT = prior.OUT.parent / "full-valley-lines-v35.1"
WORK = prior.WORK.parent / "full-valley-lines-v35.1"
MANIFEST, SHAPES = OUT / "north-source.json", OUT / "north-inputs.json.gz"
TILES = tuple(f"{x}-{y}" for x in (2594, 2595, 2596) for y in (1203, 1204, 1205))


def frames(tile):
    yield from prior.run.source.source.frames(
        "Bern", tile, folder=WORK, manifest=MANIFEST, swiss_shapes=SHAPES
    )


def prime(tile):
    for uid, im, roof, g in frames(tile):
        base, key = prior.run.batch.previous(uid, im, roof, g)
        prior.run.options(uid, im, roof, g, base, key)
    print(tile, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("reserve", "warm"))
    args = parser.parse_args()
    if args.stage == "reserve":
        used = [
            *prior.OUT.glob("*-source.json"),
            *prior.run.OUT.glob("*-source.json"),
            prior.earlier.MANIFEST,
        ]
        if any(set(TILES) & set(prior.earlier.read(p)["tiles"]) for p in used):
            raise ValueError("Confirmation tiles were previously used")
        prior.run.source.source.reserve_swiss(
            folder=WORK,
            manifest=MANIFEST,
            shapes=SHAPES,
            tiles=TILES,
            sheet="1166-21",
            per_tile=85,
            seed="full-valley-lines-v35.1/north/",
        )
    else:
        with ProcessPoolExecutor(7, initializer=prior.run.train.dev.init) as pool:
            list(pool.map(prime, TILES))
