"""Second opinion on the same first choice. No IDs, truth or location enter scoring."""

import numpy as np
from shapely import Polygon

from .roof_lower_selection import draw

GEOMETRY = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    29,
    30,
]
RANGE = [0, 1, 3, 4, 8, 16, 19, 23, 25, 31, 36, 37, 38, 43, 44, 48, 51]


def physical(x, h):
    height = h[..., 23]
    step = h[..., 37]
    # Robust normal height ranges, varied slopes. Avoid losing true surfaces with a soft edge.
    return np.stack(
        [
            np.abs(height - 3).clip(0, 4),
            np.abs(h[..., 8] - 2.8).clip(0, 4),
            np.abs(h[..., 38] - 4.5).clip(0, 5),
            np.abs(step - 2.5).clip(0, 5),
            np.abs(h[..., 36] - 2.4).clip(0, 3),
            np.minimum(1.5, height / np.maximum(1, h[..., 38])),
            step / np.maximum(x[..., 17], 1),
            np.clip(step, 0.2, 1.25),
            np.maximum(step - 5, 0),
            np.minimum(height, 2.6),
            np.minimum(h[..., 8], 2.5),
            np.minimum(h[..., 16], 0.8),
            np.minimum(x[..., 15], 45),
            np.minimum(x[..., 16], 10),
            np.minimum(x[..., 17], 4),
            np.minimum(x[..., 21], 0.3),
            np.maximum(x[..., 21] - 0.6, 0),
            np.maximum(h[..., 25] - 1, 0),
            np.minimum(h[..., 25], 0.5),
            np.minimum(h[..., 27], 0.4),
        ],
        axis=-1,
    )


def features(x, *, sides=None, laser=None, student=None, control=None, h=None):
    a = x[..., GEOMETRY]
    if h is not None:
        first = np.concatenate([a, h[..., RANGE], physical(x, h)], axis=-1)
        ends = sides[..., [0, 1, 9, 10, 18, 19, 27, 30, 36, 37]]
        return first, np.concatenate([a, physical(x, h), ends], axis=-1)
    extra = (
        control[..., :3]
        if control is not None
        else np.concatenate([laser[..., :13], student[..., 3:13]], axis=-1)
    )
    return a, np.concatenate([a, extra], axis=-1)


def support(laser, student):
    return 0.5 * (laser[..., 3] + student[..., 3])


def margin(a, w):
    z = np.clip((a - w["mean"]) / w["scale"], -3.0, 3.0)
    return z @ w["coef"] + w["bias"]


def score(pair, weights):
    return sum(entry["weight"] * margin(pair[entry["layer"]], entry) for entry in weights)


def agreement(x, confidence, *, sides=None, h=None, drop=None):
    """Return a strong and a weaker operating point. Only strong enters the footprint."""
    width = x[..., 19]
    if h is None:
        ok = (x[..., 21] <= 0.72) & (x[..., 15] >= 16) & (width > 0.35) & (x[..., 16] >= 4.8)
        if drop is not None:
            ok = ok & (drop >= 0.35)
        return (ok & (width >= 0.65) & (confidence >= 0.55), ok & (confidence >= -0.7))
    # Different roof pitches can vary in height across their depth. Require a
    # step, two sides above ground and no intervening trough along the join.
    ok = (
        (x[..., 21] <= 0.85)
        & (x[..., 15] > 10)
        & (x[..., 16] > 3)
        & (h[..., 19] < 0.25)
        & (h[..., 16] >= 0.5)
        & (h[..., 23] >= 1.6)
        & (h[..., 37] > 0)
        & (h[..., 37] <= x[..., 17] * 2.66)
        & (h[..., 44] >= 0.5)
        & (h[..., 1] > 0.4)
    )
    trusted = (
        ok & (width >= 0.55) & (sides[..., 0] > 0.6) & (sides[..., 27] < 0.2) & (confidence >= 1.5)
    )
    return trusted, ok & (confidence >= -0.5)


def decide(
    p,
    edge,
    ring,
    index,
    g,
    baseline,
    x,
    w,
    *,
    clearance,
    complete,
    seams=(),
    veto=False,
    h=None,
    sides=None,
    laser=None,
    student=None,
    control=None,
):
    """Apply this to the earlier automatic decision only, never a saved human edit."""
    out = dict(pick=baseline, draft=None, action="retain" if baseline else "abstain", score=None)
    if not np.isfinite(g) or g <= 0 or not np.isfinite(x).all() or not np.isfinite(ring).all():
        return dict(out, action="invalid evidence")
    if h is not None and not np.isfinite(h).all():
        h = None
    if h is None and control is None and (laser is None or student is None):
        return dict(out, action="missing photo")
    kind = "measured" if h is not None else ("control" if control is not None else "photo")
    if h is not None and (sides is None or not np.isfinite(sides).all()):
        return dict(out, action="no side measurements")
    a = features(x, sides=sides, h=h, laser=laser, student=student, control=control)
    if not all(np.isfinite(z).all() for z in a):
        return dict(out, action="invalid evidence")
    s = float(score(a, w[kind]))
    if not np.isfinite(s):
        return dict(out, action="invalid score")
    d = float(support(laser, student)) if kind == "photo" else None
    accept, review = agreement(x, s, sides=sides, h=h, drop=d)
    out.update(score=s, drop=d, source=kind, qualified=bool(accept))
    section = Polygon(ring)
    if baseline:
        if (
            kind == "photo"
            and complete
            and "part" in baseline
            and section.equals_exact(Polygon(baseline["part"]), 1e-5)
            and (d < 0.2 or (d < 0.32 and laser[7] < 0.08))
        ):
            return dict(out, pick=None, action="weak outer eave")
        return out
    if not np.isfinite(clearance) or clearance <= 1.25 or any(section.intersects(z) for z in seams):
        return dict(out, action="neighbour")
    if veto:
        return dict(out, action="competing edge")
    if not complete:
        return dict(out, action="incomplete map")
    if not (accept or review):
        return out
    q = draw(p, edge, ring)
    if q is None:
        return dict(out, action="invalid contact")
    pick = dict(
        index=index,
        score=s,
        outline=list(q.exterior.coords),
        part=list(section.exterior.coords),
        review=True,
        level="unverified",
    )
    if accept:
        return dict(out, pick=pick, action="draw")
    return dict(out, draft=pick, action="check")
