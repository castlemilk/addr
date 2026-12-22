"""Reserve four unused 2021 aerials before fitting the parallel-fold successor."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..scene_training import atomic_json
from . import reserve_line_continuity as earlier
from . import swiss_valley_labels as survey
from .evaluate_roof_crests import read
from .heldout_valley_roofs import surveyed_valleys
from .prepare_roof_crests import surveyed_crests
from .train_valley_junctions import registered_roofs

WORK = Path(".run/fold-pairs-v16")
REPORT = Path("docs/mooroolbark-residential/fold-pairs-v16")
MANIFEST = earlier.MANIFEST.with_name("bern-2021-fold-pairs-v16.json")
DIRECTORY = WORK / "swiss-sources"
SPLITS = {
    "2593-1202": "train",
    "2594-1202": "validation",
    "2596-1201": "confirmation",
    "2597-1202": "confirmation",
}


def reserve():
    for path in MANIFEST.parent.glob("bern-2021*.json"):
        if path != MANIFEST and set(read(path)["tiles"]) & SPLITS.keys():
            raise ValueError("A reserved tile appeared in an earlier experiment")
    previous = read(earlier.MANIFEST)
    if not MANIFEST.exists():
        template = previous["tiles"]["2595-1201"]["url"]
        with ThreadPoolExecutor(4) as pool:
            assets = pool.map(earlier.asset, [template.replace("2595-1201", tid) for tid in SPLITS])
            atomic_json(
                MANIFEST,
                {
                    **previous,
                    "tiles": {
                        k: {**src, "split": SPLITS[k]}
                        for k, src in zip(SPLITS, assets, strict=True)
                    },
                },
            )
    pin = read(MANIFEST)
    if {k: v["split"] for k, v in pin["tiles"].items()} != SPLITS or pin["buildings"] != previous[
        "buildings"
    ]:
        raise ValueError("Unexpected imagery allocation or roof-survey sheet")
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    sheet = DIRECTORY / "bern.citygml.zip"
    if not sheet.exists() and (earlier.DIRECTORY / sheet.name).exists():
        sheet.symlink_to((earlier.DIRECTORY / sheet.name).resolve())
    original = survey.MANIFEST
    try:
        survey.MANIFEST = MANIFEST
        survey.sources(DIRECTORY, fetch=True)
        survey.ensure_partitions(DIRECTORY)
    finally:
        survey.MANIFEST = original


def cases(tile, directory=DIRECTORY, manifest=MANIFEST):
    spec = read(manifest)["tiles"][tile]
    for uid, photo, roof, g, offset, tri in registered_roofs(directory, tile, spec):
        labels = surveyed_crests(tri)
        labels["valley"] = surveyed_valleys(tri)
        refs = {}
        for kind in ("ridge", "hip", "valley"):
            xy = np.array(labels[kind], float).reshape(-1, 2)
            xy[:, 1] = 1000 - xy[:, 1]
            refs[kind] = (xy / g - 0.5 + offset).reshape(-1, 2, 2).tolist()
        yield str(uid), photo, roof, g, refs, None


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    reserve()
