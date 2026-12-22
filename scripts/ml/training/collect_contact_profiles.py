"""Measure the same evidence for development and test without access to labels."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely import from_wkt

from .. import roof_wall_profile as contact
from .. import roof_wall_sections as wall
from .collect_wall_sections import collected, file_for, locate, paths, raster
from .outer_wall_roofs import tasks as outer_jobs
from .reserve_contact_check import CACHE, GROUPS, digest, read, write
from .reserve_contact_check import jobs as fresh_jobs
from .wall_replay import tables

DEV = ("fit", "validation")
KNOWN = ("wall", "outer", "oblique", "trial", "confirm")
G = 0.125


def jobs(g):
    if g in DEV:
        return paths(g)
    if g in GROUPS:
        return fresh_jobs(g)
    if g == "outer":
        return outer_jobs()
    if g in KNOWN:
        return tables(g)
    raise ValueError(g)


def files(job):
    k = job[0] + "-" + job[1]
    return CACHE / (k + ".npz"), CACHE / (k + ".meta.json")


def stamp(job):
    return [
        digest(Path(f)) for f in (__file__, contact.__file__, wall.__file__, file_for(*job[:2]))
    ]


def collect(job):
    cv2.setNumThreads(1)
    output, meta = files(job)
    if (
        output.exists()
        and meta.exists()
        and read(meta)["stamp"] == stamp(job)
        and digest(output) == read(meta)["sha"]
    ):
        return read(meta)["n"]
    data = collected(job)
    if not any(b["bank"] for b in data):
        src = None
    else:
        src = raster(job[-1])
    raw, _, folder = locate(job)
    features = []
    indices = []
    for i, (r, b) in enumerate(zip(raw, data, strict=True)):
        if r["uid"] != b["uid"]:
            raise ValueError("Different case")
        if not b["bank"]:
            continue
        rgb = cv2.imread(str(folder / (b["uid"] + ".png")))[:, :, ::-1].copy()
        z = wall.grid(rgb, G, src, b["origin"], 0.5)
        ids, x = contact.profiles(from_wkt(r["p"]), rgb, G, z, b["bank"])
        if ids:
            features.append(x)
            indices.extend((i, j) for j in ids)
    x = np.vstack(features) if features else np.empty((0, 0), "f4")
    np.savez_compressed(output, x=x, ij=np.array(indices, dtype="i4").reshape(-1, 2))
    write(meta, dict(n=len(x), stamp=stamp(job), sha=digest(output)))
    return len(x)


def load(job):
    file, meta = files(job)
    spec = read(meta)
    if spec["stamp"] != stamp(job) or spec["sha"] != digest(file):
        raise ValueError("Different measurements")
    with np.load(file) as s:
        return s["x"], s["ij"]


if __name__ == "__main__":
    import sys

    CACHE.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(3) as pool:
        for g in sys.argv[1:] or (*DEV, *KNOWN, *GROUPS):
            print(g, sum(pool.map(collect, jobs(g))), flush=True)
