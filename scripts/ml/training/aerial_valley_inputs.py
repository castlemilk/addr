"""Cache the frozen image-only parent; deterministic geographic splits for the aerial valley study."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import roof_valley_outlets as previous
from ..query_scene_folds import place_valleys
from . import aerial_valley_roofs as fresh
from . import edit_valley_weights as archive
from .prepare_parallel_folds import compressed, saved

WORK = Path(".run/aerial-valleys-v29")
PARENT = previous.parent.digest(previous.REGISTRATION)
TIERS = ("automatic", "review")


def region(job):
    return "Bern" if job[1].endswith("bern") else "Christchurch"


def selected(split, city, uid):
    # An ID-only sample. Test areas are disjoint from fitting/calibration areas.
    return (
        archive.stable((city, uid)) % 5
        in ({"train": (0, 1), "validation": (2, 3), "test": (3,)}[split])
    )


def layers(graph):
    return dict(automatic=graph, review=graph["reviewCrests"])


def input_hash(photo, roof, g):
    h = hashlib.sha256(np.asarray(photo.size, dtype="<i4").tobytes())
    h.update(photo.tobytes())
    h.update(roof.wkb)
    h.update(np.asarray([g], dtype="<f8").tobytes())
    return h.hexdigest()


def baseline(uid, city, photo, roof, g):
    ident = input_hash(photo, roof, g)
    f = WORK / "parent" / PARENT[:16] / city / (uid + "-" + ident[:16] + ".json.gz")
    if not f.exists():
        graph = place_valleys(photo, roof, g)
        if graph["checkpointSha256"] != PARENT:
            raise ValueError("Parent drawing has changed")
        trimmed = {
            tier: {
                k: layer.get(k, []) for k in ("lines", "apexes", "parallelChecks", "disputedPairs")
            }
            for tier, layer in layers(graph).items()
        }
        compressed(f, dict(input=ident, parent=PARENT, layers=trimmed))
    record = saved(f)
    if record["input"] != ident or record["parent"] != PARENT:
        raise ValueError("Cached aerial or parent differs")
    return record["layers"]


def regional_task(task):
    split, job = task
    cv2.setNumThreads(1)
    city = region(job)
    ids = []
    for uid, photo, roof, g, _, _ in archive.cases(job):
        if selected(split, city, uid):
            baseline(uid, city, photo, roof, g)
            ids.append(uid)
    return dict(area=job[0], group=job[1], region=city, split=split, ids=ids)


def build(splits, workers):
    work = [(s, j) for s in splits for j in sorted(archive.jobs(s))]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(regional_task, work))
    for s in splits:
        group = [r for r in rows if r["split"] == s]
        path = WORK / ("roster-" + s + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        new = dict(parent=PARENT, areas=group)
        if path.exists() and json.loads(path.read_bytes()) != new:
            raise ValueError("Regional roster changed")
        path.write_text(json.dumps(new, separators=(",", ":")))
        print(s, sum(len(r["ids"]) for r in group), flush=True)


def fresh_parent(uid):
    cv2.setNumThreads(1)
    photo, roof, g, _, _ = fresh.inputs(uid)
    baseline(uid, "Christchurch", photo, roof, g)
    return uid


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits", nargs="+", choices=("train", "validation", "test", "fresh"))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if "fresh" in args.splits:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(fresh_parent, sorted(fresh.roster()[1])))
    selected_splits = [s for s in args.splits if s != "fresh"]
    if selected_splits:
        build(selected_splits, args.workers)
