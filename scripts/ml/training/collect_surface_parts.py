"""Measure components on unaltered frames, without loading any comparison geometry."""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
from shapely import from_wkt

from .. import roof_surface_components as model
from . import reserve_surface_towns as trial
from .reserve_contact_check import digest, read, write
from .reserve_surface_towns import data, jobs

CACHE = trial.bank.CACHE.parent / "contours"
OUT = trial.first.OUT
PREVIOUS = trial.first.old
REPLAY = (PREVIOUS.trial.NAME, PREVIOUS.NAME)
ARCHIVE = tuple(k for k in PREVIOUS.trial.GROUPS if k not in REPLAY)
TEST = (trial.first.NAME, trial.NAME)


def path(job):
    return CACHE / f"{job[0]}-{job[1]}.json"


def stamp(job):
    return [
        digest(Path(m.__file__)) for m in (model, model.runs, model.context, model.runs.wall)
    ] + [digest(Path(__file__)), job[2][1], job[-1].get("sha256")]


def load(job):
    obj = read(path(job))
    if obj["stamp"] != stamp(job):
        raise ValueError("Surface inputs changed")
    return obj["rows"]


def collect(job):
    cv2.setNumThreads(1)
    if path(job).exists() and read(path(job))["stamp"] == stamp(job):
        return sum(len(r["parts"]) for r in load(job))
    items, near, folder = data.inputs(job)
    surface = data.raster(job[-1]) if "path" in job[-1] else None
    rows = []
    for a, prev in zip(items, data.collected(job), strict=True):
        uid = a["uid"]
        if prev["uid"] != uid:
            raise ValueError("Mismatched capture")
        row = dict(uid=uid, sha=a["sha"], parts=[])
        rows.append(row)
        if surface is None or "origin" not in prev:
            continue
        rgb = cv2.imread(str(folder / (uid + ".png")))[:, :, ::-1].copy()
        if hashlib.sha256(rgb.tobytes()).hexdigest() != a["sha"]:
            raise ValueError("Changed photo")
        z = model.runs.wall.grid(rgb, data.G, surface, prev["origin"], 0.5)
        row["parts"] = model.detect(from_wkt(a["p"]), rgb, data.G, z, near[uid])
    write(path(job), dict(stamp=stamp(job), rows=rows))
    return sum(len(r["parts"]) for r in rows)


def collect_all(groups):
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for group in groups:
            print(group, sum(pool.map(collect, jobs(group))), flush=True)


if __name__ == "__main__":
    collect_all(sys.argv[1:] or (*data.DEV, *REPLAY, *ARCHIVE, *TEST))
