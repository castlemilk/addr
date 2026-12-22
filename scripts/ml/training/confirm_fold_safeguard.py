"""Reserve the previously unused tile directly north of the initial urban test."""

import argparse

from ..scene_training import atomic_json
from . import reserve_fold_consensus as previous
from . import swiss_valley_labels as survey
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .reserve_line_continuity import asset

TILE = "2600-1202"
MANIFEST = previous.MANIFEST.with_name("bern-2021-guarded-fold-pairs.json")
WORK = previous.WORK.parent / "fold-review-v17-1"
DIRECTORY = WORK / "swiss-sources"


def prepare():
    from .prepare_fold_consensus import records

    earlier = read(previous.MANIFEST)
    for other in MANIFEST.parent.glob("bern-2021*.json"):
        if other != MANIFEST and TILE in read(other)["tiles"]:
            raise ValueError("Confirmation aerial previously used")
    if not MANIFEST.exists():
        url = earlier["tiles"]["2600-1201"]["url"].replace("2600-1201", TILE)
        atomic_json(MANIFEST, {**earlier, "tiles": {TILE: {**asset(url), "split": "confirmation"}}})
    src = read(MANIFEST)
    if set(src["tiles"]) != {TILE} or earlier["buildings"] != src["buildings"]:
        raise ValueError("Confirmation geometry differs")
    DIRECTORY.mkdir(exist_ok=True, parents=True)
    sheet = DIRECTORY / "bern.citygml.zip"
    original = previous.DIRECTORY / sheet.name
    if not sheet.exists() and original.exists() and digest(original) == src["buildings"]["sha256"]:
        sheet.symlink_to(original.resolve())
    prior = survey.MANIFEST
    try:
        survey.MANIFEST = MANIFEST
        survey.sources(DIRECTORY, fetch=True)
        survey.ensure_partitions(DIRECTORY)
    finally:
        survey.MANIFEST = prior
    print("Original drawings", sum(1 for _ in records(TILE, True, work=WORK, directory=DIRECTORY, manifest=MANIFEST)), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()
