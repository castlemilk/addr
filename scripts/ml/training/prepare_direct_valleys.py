"""Materialize geographically split aerial chips and independent target line coordinates."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import direct_valleys as direct
from ..evaluate_valley_review import pixel_references
from ..fold_retrace import extract
from .train_valley_endpoints import labeled_roofs
from .valley_endpoint_cases import batches, source_digest

WORK = Path(".run/valley-direct-v8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def input_hash(chips, rows_json):
    key = hashlib.sha256(chips.tobytes())
    key.update(rows_json.encode())
    return key.hexdigest()


def prepare(task):
    split, job = task
    key, group = job
    cv2.setNumThreads(1)
    folder = WORK / split
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{key}-{group}.npz"
    identity = source_digest(*job) + digest(__file__) + digest(direct.__file__)
    # Re-read height and survey labels on each new training run, including revised annotations.
    chips, metadata = [], []
    for ident, photo, roof, g, refs, world, classify in labeled_roofs(job):
        chip, origin, step = direct.roof_chip(photo, roof, g)
        lines = (pixel_references(refs, world) - origin) / step
        negatives = []
        if group != "bern":
            # These are LiDAR-confirmed non-valleys. Other unmarked NZ pixels are unknown.
            optical, _ = extract(photo, roof, g)
            other = optical[classify(optical) == 0]
            negatives = ((other - origin) / step).tolist()
        chips.append(chip)
        metadata.append(dict(roof=ident, gsd=g * step, lines=lines.tolist(), negatives=negatives))
    tmp = target.with_suffix(f".{os.getpid()}.npz")
    np.savez(
        tmp,
        chips=np.asarray(chips, np.uint8),
        rows=json.dumps(metadata),
        group=group,
        identity=identity,
    )
    os.replace(tmp, target)
    print(split, key, group, len(chips), sum(len(r["lines"]) for r in metadata), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    jobs = {s: batches(s) for s in ("train", "validation")}
    if set(jobs["train"]).intersection(jobs["validation"]):
        raise ValueError("A source area occurs in both splits")
    tasks = [(s, j) for s, js in jobs.items() for j in js]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(prepare, tasks))


if __name__ == "__main__":
    main()
