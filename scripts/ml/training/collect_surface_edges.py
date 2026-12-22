"""Measurements from native aerials and heights, with no reference or score access."""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
from shapely import from_wkt

from .. import roof_edge_filters as filters
from .reserve_surface_edges import CACHE, NAME, bank, data, jobs, last, read, write


def path(j):
    return CACHE / (j[0] + "-" + j[1] + ".json")


def stamp(j):
    return [last.digest(Path(m.__file__)) for m in (filters, sys.modules[__name__])] + [
        last.digest(bank.path(j)),
        j[-1].get("sha256"),
        j[2][1],
    ]


def load(j):
    obj = read(path(j))
    if obj["stamp"] != stamp(j):
        raise ValueError("Mismatched measurement source")
    return obj["rows"]


def collect(j):
    cv2.setNumThreads(1)
    if path(j).exists() and read(path(j))["stamp"] == stamp(j):
        return sum(len(r) for r in load(j))
    parts = bank.load(j)
    src, near, folder = data.inputs(j)
    ht = None
    result = []
    for a, r, s in zip(src, parts, data.collected(j), strict=True):
        uid = a["uid"]
        if uid != r["uid"] or uid != s["uid"] or a["sha"] != r["sha"]:
            raise ValueError("Wrong crop")
        row = []
        result.append(row)
        if not r["parts"]:
            continue
        if ht is None:
            ht = data.raster(j[-1])
        rgb = cv2.imread(str(folder / (uid + ".png")))[:, :, ::-1].copy()
        if hashlib.sha256(rgb.tobytes()).hexdigest() != r["sha"]:
            raise ValueError("Photo changed")
        p = from_wkt(a["p"])
        z = bank.model.runs.wall.grid(rgb, data.G, ht, s["origin"], 0.5)
        z, delta = bank.model.register(p, z, data.G)
        for q in r["parts"]:
            if q["shift"] != delta.tolist():
                raise ValueError("Height grid no longer aligns")
            row.append(filters.measure(p, rgb, z, data.G, near[uid], (), q))
    write(path(j), dict(stamp=stamp(j), rows=result))
    return sum(len(r) for r in result)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for group in sys.argv[1:] or (*data.DEV, *last.GROUPS, NAME):
            print(group, sum(pool.map(collect, jobs(group))), flush=True)
