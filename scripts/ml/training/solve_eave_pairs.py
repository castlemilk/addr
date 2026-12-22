"""Remove common motion before changing the shape. Intersect fitted lines at shared corners."""

import numpy as np
from scipy.special import softmax
from shapely import Polygon, box
from shapely.affinity import translate

from ..eave_pairs import BINS, spans

A = BINS[:, None]
B = BINS[None, :]
GRID = np.stack(np.meshgrid(BINS, BINS), -1).reshape(-1, 2)
DIFF = np.abs(A - B)
MID = (A + B) / 2


def prob(score, length):
    # Parallel and modest tilts share one continuous prior. Never invent an acute return.
    slope = np.clip(length * 0.105, 0.12, 1.35)
    return softmax((score - 0.5 * (DIFF / slope) ** 2).ravel()).reshape(score.shape)


def align(p, g, logits):
    """Search one rigid translation for the entire roof before independent corner repair."""
    _, _, normal, span = spans(p)
    length = span * g
    weight = np.clip(length, 0, 10) * (length >= 1.0)
    if weight.sum() == 0:
        return None
    # Accumulate evidence from separated lines. A single long eave cannot fix 2D motion.
    support = []
    for z, d in zip(logits, length, strict=True):
        mass = prob(z, d)
        hist = np.bincount(
            np.rint((MID + 2.4) * 20).astype(int).ravel(), mass.ravel(), minlength=97
        )
        coords = np.arange(len(hist)) / 20 - 2.4
        support.append(np.exp(-0.5 * ((coords[None, :] - BINS[:, None]) / 0.24) ** 2) @ hist)
    projections = normal @ GRID.T
    votes = np.array(
        [np.interp(d, BINS, s, left=0, right=0) for d, s in zip(projections, support, strict=True)]
    )
    weight /= weight.sum()
    value = weight @ votes
    # Evidence for external displacement requires directionally independent runs and opposing eaves.
    v = np.argmax(value - 0.016 * np.linalg.norm(GRID, axis=1) ** 2)
    visible = (votes[:, v] > 0.26) & (weight > 0)
    if visible.sum() < 3:
        return None
    wt = weight * votes[:, v]
    cov = (normal.T * wt) @ normal
    if np.linalg.eigvalsh(cov)[0] < 0.070 or np.linalg.norm(wt @ normal) > 0.68 * wt.sum():
        return None
    # Subpixel estimate from the nearby peak. Prevent jumps into a neighbouring mode.
    close = np.linalg.norm(GRID - GRID[v], axis=1) < 0.26
    xy = softmax(value[close] * 65) @ GRID[close]
    if np.linalg.norm(xy) > 2.35:
        return None
    return dict(
        motion=xy.tolist(),
        strength=float(value[v]),
        count=int(visible.sum()),
        support=float(weight[visible].sum()),
        gain=float(value[v] - value[len(value) // 2]),
    )


def propose(p, g, logits, motion, gain_floor):
    _, _, normal, span = spans(p)
    length = span * g
    centre = normal @ np.asarray(motion)
    changes = []
    for score, d, c in zip(logits, length, centre, strict=True):
        u = prob(score, d)
        # Moving an entire line has to beat leaving the input at its registered position.
        prior = -0.5 * ((MID - c) / 0.67) ** 2
        post = np.log(u + 1e-16) + prior
        best = np.argmax(post.diagonal())
        pair = np.unravel_index(post.argmax(), post.shape)
        gain = float(post[pair] - post[best, best])
        if gain < gain_floor:
            pair = (best, best)
        i, j = pair
        local = (abs(A - BINS[i]) <= 0.301) & (abs(B - BINS[j]) <= 0.301)
        prob_mass = u * local
        mass = float(prob_mass.sum())
        # Sub-bin averaging against the original peak. Keep both estimates tied for parallel fits.
        z = softmax(post.ravel()).reshape(post.shape) * local
        a, b = np.array([(A * z).sum(), (B * z).sum()]) / z.sum() - c
        if i == j:
            a = b = (a + b) / 2
        delta = np.array([a, b])
        reason = "eligible"
        if d < 1:
            reason = "short"
        elif max(abs(BINS[i]), abs(BINS[j])) > 2.23:
            reason = "limit"
        elif np.max(abs(delta)) < 0.16:
            reason = "stable"
        elif max(abs(delta)) > 1.95 or abs(a - b) > d * 0.26:
            reason = "unlikely"
        changes.append(
            dict(
                ends=delta.tolist(),
                support=mass,
                gain=gain,
                reason=reason,
                tilt=bool(i != j),
                common=float(c),
            )
        )
    return changes


def fit(p, g, shape, proposals, floor):
    """Incident lines share one vertex. Pin near-parallel runs locally, never reject distant corners."""
    a, t, n, span = spans(p)
    delta = np.array(
        [
            e["ends"] if e["reason"] == "eligible" and e["support"] >= floor else [0.0, 0.0]
            for e in proposals
        ]
    )
    if p.interiors:
        return p, "opening"
    if not np.any(delta):
        return p, "held"
    # A near-collinear bend cannot locate an intersection. Keep the two affected lines fixed.
    stable = np.abs(np.linalg.det(np.stack([n, np.roll(n, 1, axis=0)], 1))) > 0.50
    delta[~(stable & np.roll(stable, -1))] = 0
    if not np.any(delta):
        return p, "pinned"
    start = a + n * delta[:, 0:1] / g
    end = np.roll(a, -1, axis=0) + n * delta[:, 1:2] / g
    vec = end - start
    u = vec[:, ::-1] * [1, -1]
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1.0e-8)
    mat = np.stack([u, np.roll(u, 1, axis=0)], 1)
    if (abs(np.linalg.det(mat[stable])) < 0.45).any():
        return p, "angle"
    rhs = np.stack(
        [
            np.sum((start - a) * u, axis=1),
            np.roll(np.sum((end - np.roll(a, -1, axis=0)) * u, axis=1), 1),
        ],
        1,
    )
    xy = a.copy()
    xy[stable] += np.linalg.solve(mat[stable], rhs[stable, :, None])[..., 0]
    runs = np.sum((np.roll(xy, -1, axis=0) - xy) * t, axis=1)
    if (runs < np.minimum(span * 0.95, np.maximum(0.35 / g, span * 0.48))).any() or (
        runs > span + 2.7 / g
    ).any():
        return p, "length"
    if np.max(np.linalg.norm(xy - a, axis=1)) * g > 2.3:
        return p, "move"
    q = Polygon(xy)
    if not q.is_valid or q.is_empty or not box(0, 0, shape[0] - 1, shape[1] - 1).covers(q):
        return p, "geometry"
    if not 0.72 <= q.area / p.area <= 1.28 or q.intersection(p).area / q.union(p).area < 0.65:
        return p, "area"
    return q, "fitted"


def translate_view(p, xy, g):
    return translate(p, *(np.asarray(xy) / g))
