"""Make one independent, unlabelled candidate bank from registered photo and height chips."""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
from shapely import from_wkb, from_wkt

from .. import roof_eave_runs as model
from .collect_wall_sections import CHIPS, collected, raster
from .reserve_contact_check import ROOT, digest, prev, read, write
from .reserve_eave_runs import CACHE, active, prior

G = 0.125
DEV = ("fit", "validation")


def source():
    return [digest(Path(m.__file__)) for m in [model, model.profile, model.wall]]


def path(job):
    return CACHE / f"{job[0]}-{job[1]}.json"


def inputs(job):
    g, t, s, *_ = job
    if g in DEV:
        a, near, _ = prev.inputs(t, s)
        return a, near, prev.WORK / "chips"
    file = ROOT / (t + "-inputs.json")
    if digest(file) != s[1]:
        raise ValueError(t)
    d = read(file)
    return (
        d["items"],
        {
            uid: [from_wkb(b) for name, b in near if name != uid]
            for uid, near in d["neighbours"].items()
        },
        CHIPS,
    )


def load(job):
    d = read(path(job))
    if d["stamp"] != [source(), job[2][1]]:
        raise ValueError("Stale candidates")
    return d["records"]


def collect(job):
    cv2.setNumThreads(1)
    if path(job).exists():
        return sum(len(r["candidates"]) for r in load(job))
    rows, near, folder = inputs(job)
    h = raster(job[-1]) if "path" in job[-1] else None
    records = []
    for r, old in zip(rows, collected(job), strict=True):
        if old["uid"] != r["uid"]:
            raise ValueError("Mismatched photo")
        uid = r["uid"]
        out = dict(uid=uid, sha=r["sha"], candidates=[])
        records.append(out)
        if h is None or "origin" not in old:
            continue
        rgb = cv2.imread(str(folder / (uid + ".png")))[:, :, ::-1].copy()
        if hashlib.sha256(rgb.tobytes()).hexdigest() != r["sha"]:
            raise ValueError(uid)
        z = model.wall.grid(rgb, G, h, old["origin"], 0.5)
        out["candidates"] = model.candidates(from_wkt(r["p"]), rgb, G, z, near[uid])
    write(path(job), dict(stamp=[source(), job[2][1]], records=records))
    return sum(len(r["candidates"]) for r in records)


def jobs(group):
    with active(group):
        return list(prior.prev.jobs(group))


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for group in sys.argv[1:]:
            print(group, sum(pool.map(collect, jobs(group))), flush=True)
