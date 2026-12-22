"""Check whether an already selected extension is supported on this crest and both roof planes."""

import json
from functools import lru_cache

import numpy as np

from . import ridge_continuation as base


def features(frame, lines, slot, end, new):
    axes = base.paths(lines, frame.g)
    p = axes[slot]
    start = p[end]
    anchor = p[1 - end]
    u = base.unit(start - anchor)
    delta = new - start
    if delta @ u < 0.12:
        return None
    result = np.stack([anchor, new])
    extra = np.stack([start, new])
    rivals = []
    for k, q in axes.items():
        if k == slot:
            continue
        a, b, c = base.core.parent.whole.overlap(result, q)
        if a > 0.22 and b < 1.7 and c > 0.97:
            rivals.append(
                [a, b, np.linalg.norm(q - new, axis=1).min(), np.linalg.norm(q[1] - q[0])]
            )
    rival = min(rivals, key=lambda r: r[1], default=[0, 2, 20, 0])
    return np.r_[
        np.linalg.norm(delta),
        abs(delta @ base.geom.normal(u)),
        np.linalg.norm(start - anchor),
        lines[slot].get("score", 0.5),
        len(axes),
        len(rivals),
        rival,
        frame.roof.area,
        len(frame.edges),
        base.optical(frame, p),
        base.optical(frame, extra),
        base.optical(frame, result),
    ]


@lru_cache(maxsize=1)
def policy():
    card = json.loads((base.OUT / "support-selection.json").read_bytes())
    file = base.OUT / "support.npz"
    if base.core.parent.whole.sha(file) != card["weights"]:
        raise ValueError("Unsupported-ridge check changed")
    with np.load(file, allow_pickle=False) as w:
        return dict(w), card["cuts"]


def retract(frame, lines, previous):
    tests = []
    for i in base.paths(lines, frame.g):
        for end in (0, 1):
            if previous[i]["points"][end] == lines[i]["points"][end]:
                continue
            x = features(frame, lines, i, end, base.geom.base.path(previous[i])[end] * frame.g)
            if x is not None:
                tests.append((i, end, x))
    result = [dict(q) for q in previous]
    actions = []
    if not tests:
        return result, actions
    weights, cuts = policy()
    p = base.core.prob(weights, np.stack([r[2] for r in tests]))
    for (i, end, x), score in zip(tests, p, strict=True):
        if score < cuts[family(x)]:
            continue
        points = list(result[i]["points"])
        points[end] = lines[i]["points"][end]
        result[i] = dict(result[i], points=points)
        actions.append(
            dict(action="withdraw-unsupported-extension", slot=i, end=end, probability=float(score))
        )
    return result, actions


def family(x):
    if x[0] > 0.65 * x[2] and x[5] == 0:
        return 0
    if x[5] and x[7] > 0.30:
        return 1
    return 2
