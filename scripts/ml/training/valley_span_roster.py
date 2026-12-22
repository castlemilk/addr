"""Reserve two geographically separate survey sheets for the full-span valley comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import confirm_valley_endpoint_junctions as earlier

run = earlier.previous
OUT = Path("docs/mooroolbark-residential/full-valley-lines-v35")
WORK = Path(".run/full-valley-lines-v35")
AREAS = {
    "west": ("1166-43", tuple(f"{x}-{y}" for x in (2594, 2595, 2596) for y in (1194, 1195, 1196))),
    "east": ("1167-41", tuple(f"{x}-{y}" for x in (2612, 2613, 2614) for y in (1197, 1198, 1199))),
}


def files(area):
    return WORK / area, OUT / (area + "-source.json"), OUT / (area + "-inputs.json.gz")


def reserve(area):
    sheet, tiles = AREAS[area]
    folder, manifest, shapes = files(area)
    prior_manifests = [*run.OUT.glob("*-source.json"), earlier.MANIFEST]
    for p in prior_manifests:
        other = earlier.read(p)
        if sheet in other["buildings"]["url"] or set(tiles) & other["tiles"].keys():
            raise ValueError("The earlier endpoint experiment used this area")
    run.source.source.reserve_swiss(
        folder=folder,
        manifest=manifest,
        shapes=shapes,
        tiles=tiles,
        sheet=sheet,
        per_tile=100,
        seed="full-valley-lines-v35/" + area + "/",
    )


def frames(area, tile):
    folder, manifest, shapes = files(area)
    yield from run.source.source.frames(
        "Bern", tile, folder=folder, manifest=manifest, swiss_shapes=shapes
    )


def warm(job):
    area, tile = job
    for uid, im, roof, g in frames(area, tile):
        base, key = run.batch.previous(uid, im, roof, g)
        run.options(uid, im, roof, g, base, key)
    print(area, tile, flush=True)


def jobs():
    return [(a, t) for a, (_, tiles) in AREAS.items() for t in tiles]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("reserve", "warm"))
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    with ProcessPoolExecutor(args.workers, initializer=run.train.dev.init) as pool:
        if args.stage == "reserve":
            list(pool.map(reserve, AREAS))
        else:
            list(pool.map(warm, jobs()))
