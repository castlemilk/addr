"""Freeze the previous detector's drawings before fitting or testing parallel-fold decisions."""

import argparse
import gzip
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from .. import roof_valley_recovery as parent
from .continuity_cases import cases
from .evaluate_roof_crests import read
from .fit_valley_recovery import REPORT as BASE
from .prepare_direct_valleys import digest
from .prepare_roof_crests import jobs

WORK = Path(".run/roof-parallel-folds")
REPORT = BASE.parent / "parallel-folds-v15"


def areas(split):
    if split in ("train", "validation"):
        return jobs(split)
    return read(BASE / "held-out.json")["sets"][split]["areas"]


def draw_path(split, job):
    return WORK / split / ("-".join(job) + ".json.gz")


def compressed(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(
        gzip.compress(
            json.dumps(data, separators=(",", ":"), allow_nan=False).encode(),
            compresslevel=2,
            mtime=0,
        )
    )
    os.replace(tmp, path)


def saved(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def compact(layer):
    return dict(lines=layer["lines"], apexes=layer["apexes"])


def load_drawings(split, job):
    data = saved(draw_path(split, job))
    if data["parent"] != digest(parent.REGISTRATION) or tuple(data["area"]) != tuple(job):
        raise ValueError("Previous drawing or source area changed")
    return data["items"]


def prepare(arg):
    split, job = arg
    cv2.setNumThreads(1)
    path = draw_path(split, job)
    if path.exists():
        return len(load_drawings(split, job))
    sha = digest(parent.REGISTRATION)
    items = {}
    for uid, photo, roof, g, _refs, _classify in cases(job):
        old = parent.predict(photo, roof, g)
        if uid in items or old["checkpointSha256"] != sha:
            raise ValueError("Prior roof drawing changed")
        items[uid] = dict(
            automatic=compact(old),
            review=compact(old["reviewCrests"]),
            outline=hashlib.sha256(roof.wkb).hexdigest(),
            gsd=g,
        )
    compressed(path, dict(parent=sha, area=job, items=items))
    print(split, job[0], len(items), flush=True)
    return len(items)


def records(split, job):
    items = load_drawings(split, job)
    for uid, photo, roof, g, refs, clf in cases(job):
        data = items.pop(uid)
        if data["gsd"] != g or data["outline"] != hashlib.sha256(roof.wkb).hexdigest():
            raise ValueError("Physical roof does not match the frozen drawing")
        yield uid, photo, roof, g, refs, clf, {**data["automatic"], "reviewCrests": data["review"]}
    if items:
        raise ValueError("Source roofs are missing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "splits", nargs="+", choices=("train", "validation", "regression", "additional")
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as executor:
        print(
            "Total roofs",
            sum(executor.map(prepare, [(s, j) for s in args.splits for j in areas(s)])),
        )
