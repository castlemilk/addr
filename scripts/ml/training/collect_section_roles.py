"""Cache unlabelled measurements. Reference footprints are loaded only by fit and scoring."""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
from shapely import from_wkt

from .. import roof_section_context as model
from . import check_eave_transfer as prior
from .reserve_contact_check import digest, read, write
from .reserve_section_roles import NAME, active

data = prior.data
CACHE = prior.CACHE / "structures" / "photos"
GROUPS = (*prior.GROUPS, NAME)


def signature():
    return [
        digest(Path(m.__file__))
        for m in [model, model.appearance, model.prior, model.prior.runs, model.prior.runs.wall]
    ]


def jobs(group):
    with active(group):
        return data.jobs(group)


def dest(job):
    return CACHE / f"{job[0]}-{job[1]}.json"


def stamp(job):
    return [signature(), digest(data.path(job)), job[2][1], job[-1].get("sha256")]


def load(job):
    bank = read(dest(job))
    if bank["stamp"] != stamp(job):
        raise ValueError("Stale structure context")
    return bank["rows"]


def collect(job):
    cv2.setNumThreads(1)
    if dest(job).exists():
        return sum(len(v) for v in load(job))
    src = data.load(job)
    out = [[] for _ in src]
    if any(b["candidates"] for b in src):
        items, _, photos = data.inputs(job)
        terrain = data.raster(job[-1])
        for i, (entry, r, prev) in enumerate(zip(items, src, data.collected(job), strict=True)):
            if not r["candidates"]:
                continue
            if not entry["uid"] == r["uid"] == prev["uid"]:
                raise ValueError("Photo mismatch")
            rgb = cv2.imread(str(photos / (r["uid"] + ".png")))[:, :, ::-1].copy()
            if hashlib.sha256(rgb.tobytes()).hexdigest() != r["sha"] or entry["sha"] != r["sha"]:
                raise ValueError("Stale aerial")
            z = model.prior.runs.wall.grid(rgb, data.G, terrain, prev["origin"], 0.5)
            out[i] = model.evidence(from_wkt(entry["p"]), rgb, data.G, z, r["candidates"])
            if len(out[i]) != len(r["candidates"]):
                raise ValueError("Missing heights")
    write(dest(job), dict(stamp=stamp(job), rows=out))
    return sum(map(len, out))


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for group in sys.argv[1:] or (*data.DEV, *GROUPS):
            print(group, sum(pool.map(collect, jobs(group))), flush=True)
