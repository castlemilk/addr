"""Measure colour and context using no held-out references. Cache by input and script hashes."""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import roof_cover_appearance as appearance
from .. import roof_cover_context as context
from . import collect_contact_profiles as profile
from .collect_wall_sections import CHIPS
from .reserve_contact_check import ROOT, digest, prev, read
from .reserve_cover_roofs import CACHE, jobs


def versions():
    return [digest(Path(f)) for f in (__file__, context.__file__, appearance.__file__)]


def path(job):
    return CACHE / (job[0] + "-" + job[1] + ".npz")


def stamp(job):
    return [
        *versions(),
        digest(profile.files(job)[0]),
        job[2][1],
        digest(profile.file_for(*job[:2])),
    ]


def load(job):
    with np.load(path(job)) as f:
        if list(f["versions"]) != stamp(job):
            raise ValueError("Changed input or feature code")
        return f["x"], f["ij"]


def collect(job):
    cv2.setNumThreads(1)
    if path(job).exists():
        return len(load(job)[0])
    g, t, s, site, _ = job
    if site:
        file = ROOT / (t + "-inputs.json")
        if digest(file) != s[1]:
            raise ValueError(t)
        items = read(file)["items"]
        folder = CHIPS
    else:
        items = prev.inputs(t, s)[0]
        folder = prev.WORK / "chips"
    x, ij = profile.load(job)
    data = profile.collected(job)
    features = []
    for i in np.unique(ij[:, 0]):
        uid = items[i]["uid"]
        if uid != data[i]["uid"]:
            raise ValueError("Different roof")
        rgb = cv2.imread(str(folder / (uid + ".png")))[:, :, ::-1].copy()
        if hashlib.sha256(rgb.tobytes()).hexdigest() != items[i]["sha"]:
            raise ValueError("Wrong photo")
        ids = np.flatnonzero(ij[:, 0] == i)
        features.append(context.features(rgb, 0.125, data[i]["bank"], ij[ids, 1], x[ids]))
    mat = np.vstack(features) if features else np.empty((0, 0), "f4")
    if len(mat) != len(x) or not np.isfinite(mat).all():
        raise ValueError(t)
    np.savez_compressed(path(job), x=mat, ij=ij, versions=stamp(job))
    return len(mat)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for group in sys.argv[1:]:
            print(group, sum(pool.map(collect, jobs(group))), flush=True)
