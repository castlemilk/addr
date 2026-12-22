"""Collect previously unscored buildings from the local aerial tiles, without fetching data."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from . import evaluate_layered_pitches as earlier
from . import wider_valley_sources as crops
from .predict_shadow_eaves import OUT, ROOT, digest, read, write

PRIOR = OUT.parent / "shadow-eaves"
ARCHIVE = earlier.source.ARCHIVE
ROSTER = ROOT / "roster.json"
SALT = "shadow-remainder-v1"


def prior():
    path = PRIOR / "cases.jsonl.gz"
    if digest(path) != read(PRIOR / "comparison.json")["casesSha256"]:
        raise ValueError("Archived comparison changed")
    with gzip.open(path) as f:
        return {r["id"]: r["sha"] for r in map(json.loads, f)}


def collect(job):
    src, seen = job
    spec = read(src / "source.json")
    tile = spec["tile"]
    folder = ROOT / tile / spec["city"]
    folder.mkdir(parents=True, exist_ok=True)
    if spec["tiles"][tile]["edition"] != spec["buildings"]["edition"]:
        raise ValueError("Different capture and survey editions")
    for name in ["bern.citygml.zip", tile + ".tif", tile + ".roofs.json", "survey-partitions.json"]:
        if not (folder / name).exists():
            (folder / name).symlink_to((src / name).resolve())

    def remaining(path):
        rows = read(path)
        if path.name.endswith(".roofs.json"):
            return [r for r in rows if r[0] not in seen]
        return rows

    with patch.object(crops, "WORK", folder.parent), patch.object(crops, "read", remaining):
        crops.prepare((spec, None, SALT, False))
    return read(folder / "inputs.json")


def reserve():
    seen = prior()
    jobs = [(p.parent, set(seen)) for p in sorted(ARCHIVE.glob("*/*/source.json"))]
    if len(jobs) != 14:
        raise ValueError("Incomplete source archive")
    with ProcessPoolExecutor(4, initializer=earlier.study.initialise_runtime) as pool:
        rows = [r for part in pool.map(collect, jobs) for r in part]
    earlier.study.check_inputs(rows)
    if not rows or set(seen.values()).intersection(r["image"]["sha256"] for r in rows):
        raise ValueError("No new data or prior image repeated")
    if ROSTER.exists() and read(ROSTER) != rows:
        raise ValueError("Changed sample")
    write(ROSTER, rows)
    print(len(rows), "new roofs", flush=True)


if __name__ == "__main__":
    reserve()
