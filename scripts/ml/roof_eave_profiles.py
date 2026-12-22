"""Measure whether the proposed sides end at consistent height changes in a surface grid."""

import cv2
import numpy as np


def profiles(surface, ring, g, origin=(0.0, 0.0), spacing=0.5):
    q = (np.asarray(ring) + 0.5) * g + origin
    a, b, c, d = q
    lengths = np.array([np.linalg.norm(b - a), np.linalg.norm(d - a)])
    if not np.isfinite(lengths).all() or min(lengths) < 1 or spacing <= 0:
        return None
    v, u = (b - a) / lengths[0], (d - a) / lengths[1]
    # Three independent returns. Keep samples away from the main wall and edge corners.
    starts = np.array([b, a, d])
    runs = np.array([c - b, b - a, c - d])
    outward = np.array([v, -u, u])
    t = np.linspace(0.13, 0.87, 20, dtype="f4")
    offset = np.arange(-8, 13, dtype="f4") * 0.25
    step = np.maximum(offset, -0.70 * lengths[[0, 1, 1], None])
    pts = (
        starts[:, None, None]
        + t[None, :, None, None] * runs[:, None, None]
        + step[:, None, :, None] * outward[:, None, None]
    )
    # Relative to each row's local surface, tolerate a graded roof. A wall can be
    # displaced by a return or a minor offset in the registered 0.5 m grid.
    across = np.linspace(0.1, 0.9, 20)
    depth = np.r_[np.arange(-4, 1) * 0.25, across * lengths[0]]
    centre = a + across[:, None, None] * (d - a) + depth[None, :, None] * v
    z = np.vstack([pts.reshape(-1, 2), centre.reshape(-1, 2)]) / spacing - 0.5
    if np.any(z < 0) or np.any(z >= np.asarray(surface.shape[::-1]) - 1):
        return None
    heights = cv2.remap(
        surface.astype("f4", copy=False), z[:, None, :].astype("f4"), None, cv2.INTER_LINEAR
    ).ravel()
    if not np.isfinite(heights).all() or np.ptp(heights) > 100:
        return None
    block = heights[-centre.size // 2 :].reshape(centre.shape[:2])
    h = heights[: -centre.size // 2].reshape(pts.shape[:3])
    diff = h[:, :, :-4] - h[:, :, 4:]
    drop = diff[:, :, 2:12]
    best = drop.max(2)
    where = (drop.argmax(2) - 4) * 0.25
    outside = np.median(h[:, :, 13:], axis=2)
    inside = np.median(h[:, :, :6], axis=2)
    trans = inside - outside
    front = block[:, 6:10].mean(1)
    rear = block[:, -5:-1].mean(1)
    lower = block[:, 5:]
    plane = np.median(lower)
    line = np.linspace(0.0, 1.0, len(lower[0]))
    residual = lower - (lower.mean(1, keepdims=True) + (line - 0.5) * (rear - front)[:, None] / 0.7)
    solid = (best > 1.15) & (trans > 1.25)
    edge = np.stack(
        [
            solid.mean(1),
            ((abs(where) <= 0.5) & solid).mean(1),
            np.minimum(4.0, best).mean(1),
            np.minimum(4.0, trans).clip(-1).mean(1),
            (np.abs(inside - plane) < 0.65).mean(1),
            (outside < plane - 1.35).mean(1),
            (np.abs(outside - plane) < 0.65).mean(1),
            np.std(inside, axis=1).clip(0, 2.5),
            (diff[:, :, :3].max(2) > 0.8).mean(1),
        ],
        axis=1,
    )
    side = np.sort(edge[1:], axis=0)
    gaps = np.minimum(front, block[:, :3].mean(1)) - block[:, 2:8].min(1)
    misc = [
        (gaps > 0.9).mean(),
        (gaps > 0.4).mean(),
        (abs(residual) < 0.25).mean(),
        (abs(residual) < 0.5).mean(),
        (abs(lower - plane) < 0.8).mean(),
        (abs(lower - plane) < 0.25).mean(),
        np.std(lower.mean(1)).clip(0, 3),
        np.std(front - rear).clip(0, 3),
        np.abs(plane - outside.mean() - 2.8).clip(0, 3),
        np.mean((block[:, 0] - front > 1) & (gaps < 0.4) & (rear - outside[0] > 1.2)),
        np.mean((rear - outside[0] > 1.2) & (abs(rear - front) < 0.65)),
    ]
    return np.r_[edge[0], side.ravel(), misc]
