"""Measure the candidate bank without looking at reference shapes."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import roof_span_search as search
from . import span_inputs as raw
from .reserve_cover_spans import CACHE, NAME, OUT, REPLAY, digest, jobs, read, write


def file(j):
    return CACHE / ("returns-" + j[1] + ".json")


def stamp(j):
    return [
        digest(Path(m.__file__))
        for m in (raw, search, search.runs, search.planes, search.runs.wall)
    ] + [j[0], j[2][1], j[-1].get("sha256")]


def load(j):
    spec = read(file(j))
    if spec["stamp"] != stamp(j):
        raise ValueError("Wrong candidate version")
    return spec["rows"]


def collect(j):
    if (OUT / "locked.json").exists():
        raise ValueError("Preserve sealed predictions")
    cv2.setNumThreads(1)
    if file(j).exists():
        rows = load(j)
    else:
        rows = []
        for a, p, rgb, kw in raw.inputs(j):
            z = search.grid(p, rgb, raw.G, kw)
            options = search.proposed(p, rgb, raw.G, z, kw["neighbours"]) if z is not None else []
            for q in options:
                q["x"] = np.round(q["x"].astype(float), 6).tolist()
            rows.append(
                dict(uid=a["uid"], sha=a["sha"], registered=z is not None, options=options)
            )
        write(file(j), dict(stamp=stamp(j), rows=rows))
    print(j[:2], len(rows), sum(len(r["options"]) for r in rows), flush=True)
    return len(rows)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        for group in sys.argv[1:] or ("fit", "validation", REPLAY, NAME):
            print(group, sum(pool.map(collect, jobs(group))))
