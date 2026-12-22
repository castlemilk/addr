"""Reserve original aerials and outline-only inputs for the valley endpoint benchmark."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import full_line_guard_roster as prev
from . import valley_span_roster as source

OUT = Path("docs/mooroolbark-residential/valley-edge-junction-v36")
WORK = Path(".run/valley-edge-junction-v36")
AREAS = {
    "northeast": (
        "1167-42",
        tuple(f"{x}-{y}" for x in (2616, 2617, 2618) for y in (1197, 1198, 1199)),
    ),
    "southeast": (
        "1167-34",
        tuple(f"{x}-{y}" for x in (2608, 2609, 2610) for y in (1194, 1195, 1196)),
    ),
}


def files(area):
    return WORK / area, OUT / (area + "-source.json"), OUT / (area + "-inputs.json.gz")


def reserve(area):
    folder, manifest, outlines = files(area)
    sheet, tiles = AREAS[area]
    previous = [
        *source.OUT.glob("*-source.json"),
        *source.run.OUT.glob("*-source.json"),
        source.earlier.MANIFEST,
        prev.MANIFEST,
    ]
    for path in previous:
        config = source.earlier.read(path)
        if set(tiles) & set(config["tiles"]) or sheet in config["buildings"]["url"]:
            raise ValueError("This survey area has already been used")
    source.run.source.source.reserve_swiss(
        folder=folder,
        manifest=manifest,
        shapes=outlines,
        tiles=tiles,
        sheet=sheet,
        per_tile=85,
        seed="valley-edge-junction-v36/" + area,
    )


def frames(area, tile):
    folder, manifest, shapes = files(area)
    yield from source.run.source.source.frames(
        "Bern", tile, folder=folder, manifest=manifest, swiss_shapes=shapes
    )


def warm(job):
    area, tile = job
    for uid, im, roof, g in frames(area, tile):
        base, key = source.run.batch.previous(uid, im, roof, g)
        source.run.options(uid, im, roof, g, base, key)
    print(area, tile, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("reserve", "warm"))
    args = cli.parse_args()
    with ProcessPoolExecutor(
        2 if args.stage == "reserve" else 8, initializer=source.run.train.dev.init
    ) as pool:
        if args.stage == "reserve":
            list(pool.map(reserve, AREAS))
        else:
            list(pool.map(warm, [(a, t) for a, (_, tiles) in AREAS.items() for t in tiles]))
