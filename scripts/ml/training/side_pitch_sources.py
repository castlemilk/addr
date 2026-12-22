"""Reserve other roofs on the 14 archived challenge tiles without opening their labels."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from . import check_four_valley_roofs as cross
from . import extra_joint_pitches as census
from . import wider_valley_sources as source
from .evaluate_joint_pitches import check_inputs, initialise_runtime
from .validate_valley_geographies import digest, read, write

WORK = Path(".run/side-pitches")
OUT = Path("docs/mooroolbark-residential/side-pitches")
FRESH = WORK / "fresh"
SALT = "side-extensions-independent-1"


def extract(job):
    tile, record = job
    spec = record["manifest"]
    city = spec["city"]
    folder = FRESH / tile / city
    old = cross.ROOT / tile / city
    folder.mkdir(parents=True, exist_ok=True)
    for name in ["bern.citygml.zip", tile + ".tif", tile + ".roofs.json", "survey-partitions.json"]:
        path = folder / name
        if not path.exists():
            path.symlink_to((old / name).resolve())
    if not (folder / "selection.json").exists():
        with patch.object(source, "WORK", folder.parent):
            source.prepare((spec, 135, SALT, False))
    return read(folder / "inputs.json")


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    prior = cross.study.OUT / "review/cases.jsonl.gz"
    with gzip.open(prior) as f:
        seen = {c["id"]: c["sha"] for c in map(json.loads, f)}
    spec = read(cross.DEST / "sample.json")["sources"]
    with ProcessPoolExecutor(4, initializer=initialise_runtime) as pool:
        groups = list(pool.map(extract, sorted(spec.items())))
    photos = set(seen.values())
    # Round-robin in a deterministic, salted order. No topology filter.
    batches = [
        [r for r in batch if r["id"] not in seen and r["image"]["sha256"] not in photos]
        for batch in groups
    ]
    rows = [b[k] for k in range(135) for b in batches if k < len(b)][:836]
    if len(rows) != 836:
        raise ValueError("Not enough new roofs")
    check_inputs(rows)
    write(FRESH / "roster.json", rows)
    record = dict(
        salt=SALT,
        upstream=cross.trial.version(),
        previous=digest(prior),
        roster=digest(FRESH / "roster.json"),
        source=digest(cross.DEST / "sample.json"),
        answers={
            k: digest(FRESH / k / v["manifest"]["city"] / "answers.json") for k, v in spec.items()
        },
        inputs=[dict(id=r["id"], tile=r["tile"], sha=r["image"]["sha256"]) for r in rows],
    )
    dest = OUT / "sample.json"
    if dest.exists() and read(dest) != record:
        raise ValueError("Changed sample")
    write(dest, record)
    for key in ("base", "graphs"):
        (FRESH / key).mkdir(exist_ok=True)
    results = {}
    with ProcessPoolExecutor(6, initializer=initialise_runtime) as pool:
        for i, (uid, sha) in enumerate(pool.map(predict, rows, chunksize=3), 1):
            results[uid] = sha
            if i % 50 == 0:
                print(i, "baseline", flush=True)
    if record["upstream"] != cross.trial.version() or len(results) != len(rows):
        raise ValueError("Changed parent")
    write(FRESH / "seal.json", dict(sample=digest(dest), files=results))


def predict(r):
    with patch.object(census, "ROOT", FRESH):
        return census.predict(r)


if __name__ == "__main__":
    prepare()
