"""Decision tracing for straight-eave inference. Never consume labels in this module.

An event explains one inference: offsets are outward metres on CCW Shapely rings,
coordinates are native pixel centres. Probability mass describes a peak, not accuracy.
"""

import numpy as np
from shapely import Polygon, box

from .roof_corner_anchors import spans


def observe(p, g, logits, pair, radius):
    """Decode the evidence used by the head and assert parity with the actual decision."""
    a, _, n, length = spans(p)
    d, q = pair
    if (
        logits.ndim != 2
        or len(a) != len(logits)
        or not np.isfinite(logits).all()
        or logits.shape[1] % 2 != 1
        or logits.shape[1] < radius * 2 + 1
        or not np.isfinite(g)
        or g <= 0
    ):
        raise ValueError("Bad observation")
    c = logits.shape[-1] // 2
    bins = np.arange(-radius, radius + 1)
    z = logits[:, c + bins].astype(float)
    weights = np.exp(z - z.max(1, keepdims=True))
    prob = weights / weights.sum(1, keepdims=True)
    result = []
    for i, curve in enumerate(prob):
        peak = bins[curve.argmax()]
        keep = np.abs(bins - peak) <= 3
        mass = curve[keep].sum()
        estimate = float((curve[keep] @ bins[keep]) / mass * 0.1)
        if abs(peak) >= radius - 1:
            reason = "limit"
        elif length[i] * g < 1:
            reason = "short"
        elif abs(estimate) <= 0.14:
            reason = "stable"
        else:
            reason = "eligible"
        if not np.isclose(
            [mass, estimate if reason == "eligible" else 0], [q[i], d[i]], atol=1e-6
        ).all():
            raise ValueError("Head decision drift")
        maxima = (curve >= np.r_[-1, curve[:-1]]) & (curve >= np.r_[curve[1:], -1]) & (~keep)
        alt = int(np.argmax(np.where(maxima, curve, -1)))
        result.append(
            dict(
                start=a[i].tolist(),
                end=a[(i + 1) % len(a)].tolist(),
                normal=n[i].tolist(),
                metres=float(length[i] * g),
                peak=int(peak),
                offset=estimate,
                mass=float(q[i]),
                state=reason,
                alternative=float(bins[alt] / 10) if maxima.any() else None,
                ratio=float(curve[alt] / curve.max()) if maxima.any() else 0.0,
                proposed=float(d[i]),
                curve=curve.round(7).tolist(),
            )
        )
    return result


def consensus(primary, colour, tolerance):
    d, q = primary
    other, score = colour
    accept = (other * d > 0) & (np.abs(d - other) <= tolerance)
    return np.where(accept, d, 0.0), np.minimum(q, score)


def geometry(p, g, delta, size, actual):
    """Explain the first failed whole-ring test. The model itself supplies actual."""
    at, t, n, span = spans(p)
    shift = np.asarray(delta)

    def outcome(status, indices=(), value=None):
        if (status == "drawn") == p.equals_exact(actual, 1e-7):
            raise ValueError("Geometry decision drift")
        return dict(reason=status, indices=[int(i) for i in indices], value=value)

    if p.interiors:
        return outcome("holes")
    if not np.any(shift):
        return outcome("no_vote")
    if not p.is_valid:
        return outcome("invalid_input")
    mat = np.stack([n, np.roll(n, 1, axis=0)], 1)
    near = np.abs(np.linalg.det(mat)) < 0.65
    if near.any():
        return outcome("angle", np.flatnonzero(near))
    rhs = np.stack([shift, np.roll(shift, 1)], 1) / g
    xy = at + np.linalg.solve(mat, rhs[..., None])[..., 0]
    runs = np.sum((np.roll(xy, -1, axis=0) - xy) * t, axis=1)
    small = runs < np.maximum(0.35 / g, 0.38 * span)
    if small.any():
        return outcome("collapse", np.flatnonzero(small), float(runs[small].min() * g))
    long = runs > span + 3.2 / g
    if long.any():
        return outcome("stretch", np.flatnonzero(long), float(np.max((runs - span) * g)))
    v = Polygon(xy)
    if not v.is_valid or v.is_empty:
        return outcome("crossing")
    w, h = size
    if not box(0, 0, w - 1, h - 1).covers(v):
        return outcome("frame", np.flatnonzero(((xy < 0) | (xy > [w - 1, h - 1])).any(1)))
    ratio = v.area / p.area
    if not 0.5 <= ratio <= 1.45:
        return outcome("area", value=ratio)
    overlap = p.intersection(v).area / p.union(v).area
    if overlap < 0.48:
        return outcome("overlap", value=overlap)
    if not actual.equals_exact(v, 1e-7):
        raise ValueError("Different corners")
    return outcome("drawn")


def explain(p, g, pair, floor, size, actual):
    d, q = pair
    requested = np.where(q >= floor, d, 0)
    guard = geometry(p, g, requested, size, actual)
    moved = requested if guard["reason"] == "drawn" else np.zeros(len(d))
    return dict(cutoff=floor, requested=requested.tolist(), drawn=moved.tolist(), **guard)
