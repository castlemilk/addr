"""Reserve every still-unused building in the local 14-tile image cache."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from . import evaluate_side_pitches as previous
from . import extra_joint_pitches as census
from .validate_valley_geographies import digest, read, write

OUT = Path("docs/mooroolbark-residential/layered-pitches")
WORK = Path(".run/layered-pitches")
FRESH = WORK / "fresh"
BASE = previous.OUT / "cases.jsonl.gz"
ARCHIVE = previous.FRESH


def reserve():
    if digest(BASE) != read(previous.OUT / "comparison.json")["casesSha256"]:
        raise ValueError("Changed reference")
    with gzip.open(BASE) as f:
        seen = {c["id"]: c["sha"] for c in map(json.loads, f)}
    photos = set(seen.values())
    rows = [
        r
        for path in sorted(ARCHIVE.glob("*/*/inputs.json"))
        for r in read(path)
        if r["id"] not in seen and r["image"]["sha256"] not in photos
    ]
    previous.study.check_inputs(rows)
    if len(rows) != 733:
        raise ValueError("Changed archive")
    sample = dict(
        parent=previous.fingerprint(),
        reference=digest(BASE),
        answers=read(previous.OUT / "sample.json")["answers"],
        inputs=[dict(id=r["id"], tile=r["tile"], sha=r["image"]["sha256"]) for r in rows],
    )
    return rows, sample


def predict(row):
    with patch.object(census, "ROOT", FRESH):
        return census.predict(row)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    for sub in ("base", "graphs"):
        (FRESH / sub).mkdir(exist_ok=True, parents=True)
    rows, sample = reserve()
    file = OUT / "sample.json"
    if file.exists() and read(file) != sample:
        raise ValueError("Different sample")
    write(file, sample)
    h = {}
    with ProcessPoolExecutor(6, initializer=previous.study.initialise_runtime) as pool:
        for i, (uid, sha) in enumerate(pool.map(predict, rows), 1):
            h[uid] = sha
            if i % 50 == 0:
                print(i, "base graphs", flush=True)
    if sample["parent"] != previous.fingerprint() or len(h) != len(rows):
        raise ValueError("Changed parent or incomplete run")
    write(FRESH / "seal.json", dict(sample=digest(file), files=h))
    print(len(h), "reserved", flush=True)


if __name__ == "__main__":
    main()
