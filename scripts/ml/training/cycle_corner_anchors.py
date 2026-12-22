"""A corner is an intersection of two supporting lines. Optimise all lines on a closed cycle."""

import cv2
import numpy as np
from shapely import Polygon

from .peak_corner_anchors import support
from .run_corner_anchors import model

SHIFTS = np.arange(-6, 7) * 0.2
ZERO = len(SHIFTS) // 2


def intersections(p, g):
    a, t, n, span = model.spans(p)
    frame = np.stack((np.roll(n, 1, 0), n), axis=1)
    if len(a) < 4 or len(a) > 60 or p.interiors or (np.abs(np.linalg.det(frame)) < 0.88).any():
        return None
    grid = np.stack(np.meshgrid(SHIFTS, SHIFTS, indexing="ij"), axis=-1)
    points = a[:, None, None, :] + np.einsum("kij,abj->kabi", np.linalg.inv(frame), grid) / g
    return points, t, n, span


def rays(e, mesh, g, origin=(0.0, 0.0)):
    points, t, n, span = mesh
    # Look in both directions on the two arms, including continuation beyond a corner.
    centre = (points + np.asarray(origin) / g).reshape(len(t), -1, 1, 2)
    attrs = []
    for along, normal in [(-np.roll(t, 1, 0), np.roll(n, 1, 0)), (t, n)]:
        along = along[:, None, None, :]
        normal = normal[:, None, None, :]
        bands = []
        for radius in (0.22, 0.60):
            pos = np.asarray([-0.80, -0.38, 0.25, 0.50, 0.90, 1.4])
            offsets = (along * pos[None, None, :, None]) / g
            grid = centre + offsets
            delta = normal * radius / g
            # OpenCV remap limits each dimension to 32766, so fold all samples per turn.
            pair = np.concatenate([grid - delta, grid + delta], axis=2)
            loc = pair.reshape(len(t), -1, 2).astype("f")
            feats = cv2.remap(
                e.signals, loc, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            ).reshape(*pair.shape[:-1], -1)
            left, right = np.split(feats, 2, axis=2)
            diff = left - right
            for v in [
                np.linalg.norm(diff[..., :3], axis=-1),
                diff[..., :3].mean(-1),
                diff[..., 3],
            ]:
                bands.extend(
                    (
                        v[:, :, 2:].mean(2),
                        v[:, :, 2:].min(2),
                        v[:, :, :2].mean(2),
                        v[:, :, 2:4].mean(2) - v[:, :, :2].mean(2),
                    )
                )
            for v in (left, right):
                bands.extend(
                    (
                        v[:, :, 2:, :3].mean((2, 3)),
                        v[:, :, 2:, 3].mean(2),
                        v[:, :, 2:, 4].mean(2),
                        v[:, :, 2:, 5].mean(2),
                        v[:, :, 2:, 6].mean(2),
                    )
                )
        attrs.append(np.stack(bands, axis=2))
    a, b = attrs
    turn = np.sum(np.roll(t, 1, 0) * n, axis=1)
    return np.concatenate(
        [
            np.minimum(a, b),
            np.maximum(a, b),
            np.broadcast_to(np.sign(turn[:, None, None]), a[:, :, :1].shape),
        ],
        axis=2,
    ).astype("f")


def optimise(cost):
    """Max-sum on a ring. State i is one eave offset. Pair (i-1,i) is the corner."""
    length, k, _ = cost.shape
    # Enumerate the initial state and retain the best predecessor for each next state.
    paths = cost[0].copy()
    links = []
    for i in range(1, length):
        pairs = paths[:, :, None] + cost[i][None, :, :]
        links.append(pairs.argmax(1))
        paths = pairs.max(1)
    root = int(np.diag(paths).argmax())
    state = [root]
    for link in links[::-1]:
        state.append(int(link[root, state[-1]]))
    return np.array(state[::-1]), float(paths[root, root])


def fit_polygon(e, base, g, corner, eave):
    mesh = intersections(base, g)
    if mesh is None:
        return base, 0, {}
    points, t, n, span = mesh
    scores = model.likelihood(eave, model.features(e, base, g)[1])
    offsets = [shift for shift, val, sure in support(scores, n, span * g) if sure and val > 0.48]
    origin = np.median(offsets, axis=0) if len(offsets) >= 3 else np.zeros(2)
    x = rays(e, mesh, g, origin)
    joint = model.likelihood(corner, x).reshape(points.shape[:3])
    sides = np.array(
        [np.interp(SHIFTS + origin @ v, model.DELTA, s) for s, v in zip(scores, n, strict=True)]
    )
    # Each eave has one vote. Both adjoining arms vote jointly at the intersection.
    gain = sides - sides[:, [ZERO]]
    turn = joint - joint[:, ZERO, ZERO][:, None, None]
    changed = SHIFTS != 0
    score = (
        0.85 * turn
        + gain[:, None, :]
        - 0.30 * changed[None, None, :]
        - 0.18 * abs(SHIFTS)[None, None, :]
    )
    state, total = optimise(score)
    m = int((state != ZERO).sum())
    log = dict(origin=origin.tolist(), moves=m, gain=total)
    if not m or total <= 0:
        return base, 0, log
    v = points[np.arange(len(t)), np.roll(state, 1), state]
    q = Polygon(v)
    if (
        not q.is_valid
        or (np.sum((np.roll(v, -1, 0) - v) * t, axis=1) * g < 0.23).any()
        or (q ^ base).area > 0.17 * base.area
    ):
        log["refused"] = True
        return base, 0, log
    return q, total / m, log
