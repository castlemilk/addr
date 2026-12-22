"""Choose the addition and withdrawal cutoffs without using a Mooroolbark or test drawing."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import cv2
import numpy as np

from .. import intersecting_pitch_valleys as model
from ..roof_shape_model import estimates
from .small_eave_returns import digest
from .terrace_rim_learning import photographed, reference_pairs
from .train_intersecting_pitches import CORPUS, FEATURES, MODEL, WORK, parent_ids, rows

ADD = np.arange(0.12, 0.98, 0.02).round(2)
REMOVE = np.array(
    [0, 0.0001, 0.001, 0.003, 0.005, 0.01, 0.015, 0.025, 0.04, 0.06, 0.09, 0.12, 0.16, 0.22, 0.28]
)


@cache
def weights():
    with np.load(MODEL.with_suffix(".npz")) as z:
        return dict(z)


def independent(row):
    cv2.setNumThreads(1)
    with np.load(FEATURES / "calibration" / (row["id"] + ".npz")) as z:
        p, x, m = z["p"], z["x"], z["matches"]
    if not len(p):
        return []
    scores = estimates(x, weights()).ravel()
    selected = model.shortlist(p, scores, ADD.min())
    return [(float(scores[i]), m[i].nonzero()[0].tolist()) for i in selected]


def existing(row):
    cv2.setNumThreads(1)
    graph = json.loads((WORK / "calibration-graphs" / (row["id"] + ".json")).read_bytes())
    roof, g, _, _, views = photographed(row)
    if not model.allowed(graph, roof, g):
        return []
    old = [q for q in graph["lines"] if q["kind"] == "valley" and len(q["points"]) == 2]
    if not old:
        return []
    e = model.evidence
    from shapely.affinity import scale

    shape = scale(roof, xfact=g, yfact=g, origin=(0, 0))
    paths = np.array([q["points"] for q in old]) * g
    x = e.design(paths, e.corners(shape), shape, views, [e.observed(v, g) for v in views], g)
    refs = (
        np.array([q["points"] for q in row["internalLines"] if q["kind"] == "valley"]).reshape(
            -1, 2, 2
        )
        * g
    )
    return list(
        zip(
            estimates(x, weights()).ravel().tolist(),
            reference_pairs(paths, refs).any(1).tolist(),
            strict=True,
        )
    )


def calibrate():
    validation = rows("calibration")
    with ProcessPoolExecutor(6) as pool:
        found = list(pool.map(independent, validation, chunksize=8))
    grid = []
    for cut in ADD:
        tp = fp = 0
        for candidates in found:
            used = set()
            for score, refs in candidates:
                if score < cut:
                    continue
                available = set(refs) - used
                if available:
                    tp += 1
                    used.add(min(available))
                else:
                    fp += 1
        grid.append(dict(cut=float(cut), recovered=tp, false=fp))
    # Maximise the number of distinct matches at a surveyed precision of at least 60%.
    passing = [v for v in grid if v["recovered"] >= 4 and v["recovered"] >= 1.5 * v["false"]]
    threshold = (
        max(passing, key=lambda r: (r["recovered"], -r["false"]))["cut"] if passing else 1.01
    )
    print("calibrated additions", threshold, grid, flush=True)
    selection = parent_ids()
    with ProcessPoolExecutor(5) as pool:
        groups = list(pool.map(existing, selection, chunksize=4))
    marked = [q for group in groups for q in group]
    cuts = [
        dict(
            cut=float(c),
            preserved=int(sum(hit and score >= c for score, hit in marked)),
            lost=int(sum(hit and score < c for score, hit in marked)),
            removedFalse=int(sum(not hit and score < c for score, hit in marked)),
        )
        for c in REMOVE
    ]
    # Leave a margin for lower contrast or different ground resolutions in another city.
    safe = [q for q in cuts if q["lost"] == 0 and q["preserved"] >= 5]
    prune = max((q["cut"] for q in safe), default=0)
    if prune:
        prune = max((q["cut"] for q in safe if q["cut"] <= prune * 0.6), default=0)
    summary = dict(
        version=model.VERSION,
        weightsSha256=digest(MODEL.with_suffix(".npz")),
        trainRoofs=len(rows("train")),
        separateLocalTrainingRoofs=22,
        calibrationRoofs=len(validation),
        calibrationParentRoofs=len(selection),
        fitManifest=digest(CORPUS / "train.jsonl"),
        calibrationManifest=digest(CORPUS / "calibration.jsonl"),
        add=threshold,
        lowSlopeAdd=min(1.01, threshold + 0.12),
        withdraw=prune,
        additions=grid,
        withdrawals=cuts,
    )
    MODEL.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print("calibrated withdrawals", prune, cuts, flush=True)


if __name__ == "__main__":
    calibrate()
