"""Pin previously unused Swiss tiles for a new, geographically separate test of parallel axes."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2

from ..scene_training import atomic_json
from . import confirm_fold_safeguard as previous
from . import swiss_valley_labels as survey
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_fold_consensus import records
from .reserve_line_continuity import asset

TILES = ("2599-1202", "2601-1202")
WORK = previous.WORK.parent / "roof-pair-axes-v18"
MANIFEST = previous.MANIFEST.with_name("bern-2021-roof-pair-axes.json")
DIRECTORY = WORK / "swiss-sources"


def cases(tile, prepare=False):
    return records(tile, prepare, work=WORK, directory=DIRECTORY, manifest=MANIFEST)


FINAL_TILES = ("2598-1201", "2598-1202")
FINAL_MANIFEST = MANIFEST.with_name("bern-2021-roof-axis-confirmation.json")
FINAL_WORK = WORK / "confirmation"


def final_cases(tile, prepare=False):
    return records(
        tile,
        prepare,
        work=FINAL_WORK,
        directory=FINAL_WORK / "swiss-sources",
        manifest=FINAL_MANIFEST,
    )


def draw(arg):
    tile, final = arg
    cv2.setNumThreads(1)
    print(tile, sum(1 for _ in (final_cases if final else cases)(tile, True)), flush=True)


def reserve(final=False):
    tiles, manifest, directory = (
        (FINAL_TILES, FINAL_MANIFEST, FINAL_WORK / "swiss-sources")
        if final
        else (TILES, MANIFEST, DIRECTORY)
    )
    reserve_sources(tiles, manifest, directory)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(draw, [(t, final) for t in tiles]))


def reserve_sources(
    tiles, manifest, directory, *, template=previous.MANIFEST, source_directory=previous.DIRECTORY
):
    old = read(template)
    for path in manifest.parent.glob("bern-2021*.json"):
        if path != manifest and set(tiles).intersection(read(path)["tiles"]):
            raise ValueError("Geography was already used")
    if not manifest.exists():
        source_tile = next(iter(old["tiles"]))
        src = old["tiles"][source_tile]["url"]
        with ThreadPoolExecutor(2) as pool:
            assets = list(pool.map(asset, [src.replace(source_tile, t) for t in tiles]))
        atomic_json(
            manifest,
            {
                **old,
                "tiles": {
                    t: {**v, "split": "confirmation"} for t, v in zip(tiles, assets, strict=True)
                },
            },
        )
    pinned = read(manifest)
    if set(pinned["tiles"]) != set(tiles) or pinned["buildings"] != old["buildings"]:
        raise ValueError("Reserved photos or survey edition changed")
    directory.mkdir(parents=True, exist_ok=True)
    original = source_directory / "bern.citygml.zip"
    shared = directory / original.name
    if not shared.exists() and original.exists() and digest(original) == old["buildings"]["sha256"]:
        shared.symlink_to(original.resolve())
    prior = survey.MANIFEST
    try:
        survey.MANIFEST = manifest
        survey.sources(directory, fetch=True)
        survey.ensure_partitions(directory)
    finally:
        survey.MANIFEST = prior


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--final", action="store_true")
    reserve(p.parse_args().final)
