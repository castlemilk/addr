"""Verify split separation and identify nested footprint targets on common source pixels."""

from collections import Counter
from itertools import combinations

import numpy as np
from PIL import Image
from shapely import box
from shapely.affinity import translate

from . import judge_corner_anchors as judge
from .run_corner_anchors import OUT, PRED, digest, fit, io, read, save


def audit():
    origins = read(io.REG)
    loc = {}
    layers = {}
    for r in read(PRED):
        if r["kind"] != "local":
            continue
        k = r["code"]
        path = r["photo"]["path"]
        with Image.open(path) as im:
            w, h = im.size
        x, y = origins[k]["origin"]
        loc[k] = (path, box(x, y, x + w, y + h))
        layers[k] = "local"
    crops = read(fit.SPLIT)["rows"]
    marks = read(fit.MARKS)["rows"]
    for r in marks.values():
        if not r["eligible"]:
            continue
        s = crops[r["source"]]
        loc[r["sha"]] = (s["photo"], box(*s["bounds"]))
        layers[r["sha"]] = r["role"]
    for i, j in combinations(layers, 2):
        if layers[i] != layers[j] and loc[i][1].intersection(loc[j][1]).area > 0:
            raise ValueError((i, j))
    targets = {}
    meta = {}
    for part, rows in read(judge.DETAIL).items():
        if part not in ("accepted", "edited"):
            continue
        for r in rows:
            k = r["code"]
            targets[k] = translate(io.poly(r["truth"]), *origins[k]["origin"])
            meta[k] = dict(group=part, number=r["number"], code=k)
    pairs = []
    for i, j in combinations(targets, 2):
        p, q = targets[i], targets[j]
        if not p.intersects(q):
            continue
        area = p.intersection(q).area
        covered = area / min(p.area, q.area)
        if covered <= 0.40:
            continue
        shared = loc[i][1].intersection(loc[j][1])

        def patch(k, region=shared):
            a, b = origins[k]["origin"]
            xmin, t, r, d = map(int, region.bounds)
            with Image.open(loc[k][0]) as im:
                return np.asarray(im.convert("RGB"))[t - b : d - b, xmin - a : r - a]

        left, right = patch(i), patch(j)
        pairs.append(
            dict(
                first=meta[i],
                second=meta[j],
                coverage=covered,
                iou=area / (p.area + q.area - area),
                sharedPixels=left.shape[0] * left.shape[1],
                sameRGB=float(np.mean((left == right).all(2))),
            )
        )
    return dict(
        files={str(f): digest(f) for f in (fit.SPLIT, fit.MARKS, io.REG, judge.DETAIL)},
        images=dict(Counter(layers.values())),
        overlapBetweenPartitions=0,
        review=pairs,
    )


if __name__ == "__main__":
    info = audit()
    dest = OUT / "sites.json"
    if not dest.exists():
        save(dest, info)
    if read(dest) != info:
        raise ValueError("Inputs changed")
    print(info["images"])
    for pair in info["review"]:
        print(
            pair["first"]["number"],
            pair["second"]["number"],
            pair["coverage"],
            pair["iou"],
            pair["sameRGB"],
        )
