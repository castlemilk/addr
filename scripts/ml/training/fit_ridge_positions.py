"""Directly fit native ridge endpoint coefficients from Bern's surveyed roof lines."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.optimize import least_squares

from .. import ridge_position as pos
from .. import roof_crest_detail as parent
from ..scene_training import atomic_json
from .edit_wing_ridges import WORK
from .prepare_roof_crests import jobs, roof_cases


def aligned_truth(line, refs, g):
    if not len(refs):
        return None
    a = np.array(line) * g
    b = np.array(refs) * g
    rev = np.linalg.norm(b[:, ::-1] - a, axis=2).sum(1) < np.linalg.norm(b - a, axis=2).sum(1)
    b[rev] = b[rev, ::-1]
    delta = b - a
    v = a[1] - a[0]
    length = np.linalg.norm(v)
    u = v / max(1e-8, length)
    w = b[:, 1] - b[:, 0]
    n = np.linalg.norm(w, axis=1)
    near = np.linalg.norm(delta, axis=2)
    allowed = (
        (w @ u >= n * 0.94)
        & (near.max(1) < 2.8)
        & (np.minimum(length, n) > 0.53 * np.maximum(length, n))
    )
    indexed = np.flatnonzero(allowed)
    if not len(indexed):
        return None
    order = indexed[np.argsort(near[indexed].mean(1))]
    if len(order) > 1 and near[order[1]].mean() - near[order[0]].mean() < 0.45:
        return None
    return delta[order[0]]


def area(job):
    cv2.setNumThreads(1)
    features, targets, longitudinals, ids = [], [], [], []
    for uid, photo, roof, g, truth, _, _ in roof_cases(job):
        base = parent.predict(photo, roof, g)
        ridges, data = pos.prepare(photo, roof, g, base)
        if data is None:
            continue
        _, axis, normal, x, along = data
        used = False
        for i, row in enumerate(ridges):
            delta = aligned_truth(row["points"], truth["ridge"], g)
            if delta is None:
                continue
            features.extend(x[i])
            targets.extend(delta @ normal[i])
            longitudinals.extend(zip(along[i], delta @ axis[i], strict=True))
            used = True
        if used:
            ids.append(str(uid))
    return features, targets, longitudinals, ids


def main():
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(area, [j for j in jobs("train") if j[1] == "bern"]))
    x = np.array(sum([r[0] for r in rows], []))
    y = np.array(sum([r[1] for r in rows], []))
    z = np.array(sum([r[2] for r in rows], []))

    def fit(x, y):
        return least_squares(
            lambda w: np.r_[x @ w - y, np.sqrt(len(y) * 0.001) * w],
            np.zeros(x.shape[1]),
            bounds=(-1.5, 1.5),
            loss="soft_l1",
            f_scale=0.30,
        ).x

    w = np.r_[fit(x, y), fit(z[:, :1], z[:, 1])]
    if not np.isfinite(w).all():
        raise ValueError("Invalid ridge endpoint coefficients")
    atomic_json(
        WORK / "position.json",
        dict(
            weights=w.tolist(),
            features=[*pos.FEATURES, "along_junction"],
            matchedTrainingStrokes=len(y) // 2,
            contributingRoofs=sum(len(r[-1]) for r in rows),
            surveyedTrainingRoofs=sorted({uid for r in rows for uid in r[-1]}),
        ),
    )
    print(
        "Matched surveyed training strokes",
        len(y) // 2,
        "position weights",
        w.round(4).tolist(),
        flush=True,
    )


if __name__ == "__main__":
    main()
