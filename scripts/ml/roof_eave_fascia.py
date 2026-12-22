"""Compare stepped eaves in local corner coordinates on the original aerial."""

import numpy as np
from scipy.special import expit
from shapely import Polygon

from .roof_eave_layers import ccw, mag, sample, unit
from .roof_interior_valleys import logits

# t points into the run from a corner. n is always out of the roof.
T = np.arange(-10, 14) * 0.105
N = np.arange(-10, 11) * 0.105


def patches(rgb, lines, outward, g):
    t = unit(lines[:, 1] - lines[:, 0])
    along = t[:, None, :] * np.array([1, -1])[None, :, None]
    grid = (
        lines[:, :, None, None, :]
        + (
            along[:, :, None, None, :] * T[None, None, :, None, None]
            + outward[:, None, None, None, :] * N[None, None, None, :, None]
        )
        / g
    )
    clipped = np.any((grid < 0) | (grid > np.array(rgb.shape[1::-1]) - 1), axis=(1, 2, 3, 4))
    return sample(rgb, grid), clipped


def ends(p):
    # First patch is convex, second re-entrant. A fascia follows the main
    # run and turns in opposite directions at these corners. Test both arms
    # and their continuations beyond the corner. A shadow can cross that turn.
    light = p.mean(-1)
    log = np.log(0.05 + p)
    hue = log - log.mean(-1, keepdims=True)
    v = mag(p[:, :, :, 2:] - p[:, :, :, :-2])
    h = mag(p[:, :, 2:] - p[:, :, :-2])
    chroma = mag(hue[:, :, :, 2:] - hue[:, :, :, :-2])
    center = h[:, :, :, :].transpose(0, 1, 3, 2).copy()
    center[:, 0] = center[:, 0, ::-1]

    # Positive sample positions follow the observed edge. Negative ones
    # carry evidence for a conflicting continuation of that boundary.
    def curve(a):
        on = a[:, :, 12:20]
        off = a[:, :, 1:9]
        x = on.mean(2)
        y = off.mean(2)
        return [x, y, x - y, on.std(2), on.min(2)]

    def band(a):
        return a[:, :, 12:20].mean(2)

    direct = light[:, :, 12:20]
    features = [
        *curve(v),
        *curve(center[:, :, :, :19]),
        band(chroma),
        band(light),
        direct.std(2),
        band(np.abs(np.diff(light, axis=2))),
        # Bright rim flanked by darker surfaces, plus a wider shadow edge.
        band(
            np.maximum(
                0, light[:, :, :, 2:-2] - np.maximum(light[:, :, :, :-4], light[:, :, :, 4:])
            )
        ),
        band(light[:, :, :, :-4] - light[:, :, :, 4:]),
    ]
    return np.concatenate(features, axis=-1)


def features(rgb, before, after, outward, g):
    # Positive and negative training pairs share the same orthogonal frame.
    a = np.concatenate([before, after])
    p, clip = patches(rgb, a, np.concatenate([outward, outward]), g)
    x, y = np.split(ends(p), 2)
    c, d = np.split(clip, 2)
    return y - x, c | d


def oriented(r):
    # A candidate must translate exactly one side inward, preserving the
    # two nearly orthogonal returns. Inference never reads the reference.
    g = r["g"]
    p, q = (Polygon(r[k]) for k in ("before", "after"))
    if not (
        g > 0
        and p.is_valid
        and q.is_valid
        and p.area > q.area
        and q.difference(p).area * g * g < 0.001
    ):
        return
    a, b = ccw(p), ccw(q)
    moved = mag(a[:, None] - b).min(1) * g > 0.02
    idx = np.flatnonzero(moved & np.roll(moved, -1))
    if len(a) != len(b) or moved.sum() != 2 or len(idx) != 1:
        return
    prev, x, y, nxt = a[(idx[0] + np.arange(-1, 3)) % len(a)]
    u = unit(y - x)
    v = u[::-1] * [1, -1]
    arm = np.array([prev - x, nxt - y])
    if (np.abs(unit(arm) @ u) > 0.08).any() or np.prod(arm @ v) >= 0:
        return
    line = np.array([x, y])
    if arm[0] @ v > 0:
        line = line[::-1]
    target = line - v * r["evidence"]["delta"] / g
    if mag(target[:, None] - b).min(1).max() * g > 0.002:
        return
    offset = np.asarray(r["evidence"]["offset"]) / g
    if offset.shape != (2,) or not np.all(np.isfinite(offset)):
        return
    return line + offset, target + offset, v


def classify(x, weights):
    corners = expit(logits(x.reshape(len(x) * 2, -1), weights)).reshape(len(x), 2)
    # Each endpoint gets a vote. A high score at one end cannot override
    # evidence against the other end.
    return corners


def vote(scores, t):
    return bool(
        np.isfinite(scores).all()
        and len(scores) == 2
        and np.min(scores) >= 0.5
        and np.mean(scores) >= t
    )


def predict(r, rgb, head, t):
    if not r.get("evidence", {}).get("correct"):
        return dict(action="unchanged")
    if rgb is None or not np.isfinite(r["g"]) or r["g"] <= 0:
        return dict(action="hold", reason="invalid frame")
    pair = oriented(r)
    if pair is None:
        return dict(action="hold", reason="ambiguous turn")
    x, y, v = pair
    val, clip = features(rgb, x[None], y[None], v[None], r["g"])
    if clip[0]:
        return dict(action="hold", reason="clipped corner")
    score = classify(val, head)[0]
    return dict(
        action="draw" if vote(score, t) else "hold", corners=score.tolist(), line=y.tolist()
    )
