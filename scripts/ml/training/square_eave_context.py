"""Train on eaves that were snapped to right angles even when the photo disagreed."""

import hashlib
from collections import Counter

import cv2
import numpy as np
import torch
from shapely import Polygon
from shapely.affinity import translate

from ..eave_context import residual, spans
from . import collect_eave_context as dev
from .reserve_eave_context import DEV, OUT, WORK, confirm, files, read, seal, verify

PATH = WORK / "squared.pkl"
RESULT = OUT / "squared.json"


def squared(y, g, key):
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))
    v, t, _, d = spans(y)
    done = 0
    for i in np.argsort(-d):
        j = (i + 1) % len(v)
        if d[i] * g < 3 or max(abs(t[i] @ t[i - 1]), abs(t[i] @ t[j])) > 0.3:
            continue
        angle = np.arctan2(*t[i, ::-1])
        adjacent = np.arctan2(*t[[i - 1, j]].T[::-1])
        delta = float(np.mean(residual(adjacent - angle)))
        if not 0.32 < abs(delta) * d[i] * g < 1.9:
            continue
        axis = np.argmax(abs(t[i]))
        new = np.array([np.cos(angle + delta), np.sin(angle + delta)])
        correction = new * ((v[j] - v[i])[axis] / new[axis]) - (v[j] - v[i])
        u = v.copy()
        ratio = rng.choice([0.0, 0.25, 0.75, 1.0])
        u[i] -= correction * ratio
        u[j] += correction * (1 - ratio)
        p = Polygon(u, y.interiors)
        if not p.is_valid or not 0.8 < p.area / y.area < 1.2:
            continue
        offset = rng.uniform(-0.88, 0.88, 2) / g
        yield translate(p, *offset), translate(y, *offset)
        done += 1
        if done >= 3:
            return


def main():
    verify()
    confirm(read(dev.MANIFEST)["files"])
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    folds = read(dev.emb.RECORD)["folds"]
    nets = [dev.emb.load(i) for i in range(4)]
    docs = read(DEV)
    result = {role: [] for role in docs}
    for role, roofs in docs.items():
        for r in roofs:
            sc = None
            for scope, poly in dev.examples(r):
                for p, y in squared(poly, r["g"], r["id"] + scope):
                    if sc is None:
                        sc = dev.emb.scene(r)
                    result[role].extend(
                        dev.record(
                            sc, r, nets[folds.get(r["sha"], 3)], p, y, r["g"], scope, "squared"
                        )
                    )
    dev.offer.save(PATH, result)
    report = {
        key: dict(
            roofs=len(Counter(r["id"] for r in part)),
            cases=len(part),
            n=sum(len(r["ys"]) for r in part),
        )
        for key, part in result.items()
    }
    seal(
        RESULT,
        dict(stats=report, files=files(PATH, __file__, OUT / "second-check.md", dev.MANIFEST)),
    )
    print(report)


if __name__ == "__main__":
    main()
