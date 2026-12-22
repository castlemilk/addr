"""Pin a new east–west strip of Swiss roofs for a blind test of the two-model decision."""

import argparse
from concurrent.futures import ThreadPoolExecutor

from ..scene_training import atomic_json
from . import fresh_fold_roofs as earlier
from . import swiss_valley_labels as survey
from .evaluate_roof_crests import read
from .reserve_line_continuity import asset

WORK = earlier.WORK.parent / "fold-consensus-v17"
MANIFEST = earlier.MANIFEST.with_name("bern-2021-fold-consensus-confirmation.json")
DIRECTORY = WORK / "swiss-sources"
TILES = ("2599-1201", "2600-1201", "2601-1201")


def reserve():
    for path in MANIFEST.parent.glob("bern-2021*.json"):
        if path != MANIFEST and set(read(path)["tiles"]).intersection(TILES):
            raise ValueError("Blind geography already registered")
    prior = read(earlier.MANIFEST)
    if not MANIFEST.exists():
        example = prior["tiles"]["2596-1201"]["url"]
        sites = [example.replace("2596-1201", t) for t in TILES]
        sheet = prior["buildings"]["url"].replace("1166-23", "1166-24")
        with ThreadPoolExecutor(4) as pool:
            building, *photos = pool.map(asset, [sheet, *sites])
        atomic_json(
            MANIFEST,
            {
                **prior,
                "buildings": building,
                "tiles": {
                    t: {**p, "split": "confirmation"} for t, p in zip(TILES, photos, strict=True)
                },
            },
        )
    src = read(MANIFEST)
    if set(src["tiles"]) != set(TILES) or "1166-24" not in src["buildings"]["url"]:
        raise ValueError("Reserved location changed")
    prev = survey.MANIFEST
    try:
        survey.MANIFEST = MANIFEST
        survey.sources(DIRECTORY, fetch=True)
        survey.ensure_partitions(DIRECTORY)
    finally:
        survey.MANIFEST = prev


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    reserve()
