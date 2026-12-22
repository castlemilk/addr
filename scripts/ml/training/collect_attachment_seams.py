"""Gather roof evidence without reading any withheld survey outlines."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import roof_attachment_measurements as measure
from .. import roof_wall_sections as geometry
from .reserve_contact_check import digest, read, write
from .reserve_roof_seams import CACHE, jobs, profiles


def paths(job):
    return CACHE / (job[0] + "-" + job[1] + ".npz"), CACHE / (job[0] + "-" + job[1] + ".json")


def stamp(job):
    return [
        digest(Path(f))
        for f in (measure.__file__, __file__, profiles.files(job)[0], profiles.file_for(*job[:2]))
    ]


def collect(job):
    cv2.setNumThreads(1)
    path, meta = paths(job)
    if meta.exists() and path.exists():
        old = read(meta)
        if old["stamp"] == stamp(job) and old["sha"] == digest(path):
            return old["count"]
    data = profiles.collected(job)
    x, ij = profiles.load(job)
    indices = np.flatnonzero(measure.supported(x)) if len(x) else np.array([], int)
    result = []
    if len(indices):
        raw, _, folder = profiles.locate(job)
        grid = profiles.raster(job[-1])
        for i in np.unique(ij[indices, 0]):
            a = data[i]
            assert a["uid"] == raw[i]["uid"]
            rgb = cv2.imread(str(folder / (a["uid"] + ".png")))[:, :, ::-1].copy()
            z = geometry.grid(rgb, 0.125, grid, a["origin"], 0.5)
            use = indices[ij[indices, 0] == i]
            result.append(measure.measurements(rgb, z, 0.125, a["bank"], ij[use, 1], x[use]))
    mat = np.vstack(result) if result else np.empty((0, 0), "f4")
    np.savez_compressed(path, x=mat, indices=indices)
    write(meta, dict(stamp=stamp(job), sha=digest(path), count=len(mat)))
    return len(mat)


def load(job):
    path, meta = paths(job)
    old = read(meta)
    if old["stamp"] != stamp(job) or old["sha"] != digest(path):
        raise ValueError("Different source")
    with np.load(path) as data:
        return data["x"], data["indices"]


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for g in sys.argv[1:]:
            print(g, sum(pool.map(collect, jobs(g))), flush=True)
