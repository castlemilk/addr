"""Restore a locally clipped corner from its two supported eaves, keeping the other runs fixed."""

import cv2
import numpy as np
from shapely import Polygon

from . import roof_connected_eaves as net
from .roof_connected_route import hazard


def coord(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def ring(p, theta):
    xy = np.asarray(p.exterior.coords[:-1])
    return (xy - xy.mean(0)) @ coord(theta)


def side(u, v):
    # End of the clean run and how much straight material supports it.
    w = np.roll(u, -1)
    z = np.roll(v, -1)
    span = abs(u - w)
    aligned = (v < 0.24) & (z < 0.24) & (abs(v - z) < 0.08 + 0.11 * span)
    if not aligned.any():
        return None
    ii = np.flatnonzero(aligned)
    reach = np.minimum(u, w)
    i = ii[reach[ii].argmin()]
    j = i if u[i] < w[i] else (i + 1) % len(u)
    return j, span[aligned].sum(), v[j], reach[i]


def context(p, xy, point):
    # Keep unrelated points unmodified. Turn only the chain bounded by those two anchor ends.
    left, right = xy
    n = len(p.exterior.coords) - 1
    if left == right:
        return None
    a = np.asarray(p.exterior.coords[:-1])
    ix = np.arange(n)
    arc = ix[(ix - left) % n < (right - left) % n]
    arc2 = ix[(ix - right) % n < (left - right) % n]
    if np.max(np.linalg.norm(a[arc] - point, axis=1)) > np.max(
        np.linalg.norm(a[arc2] - point, axis=1)
    ):
        left, right = right, left
    b = np.roll(a, -right, axis=0)[: (left - right) % n + 1]
    if len(b) < 3:
        return None
    return Polygon(np.vstack([b, point])), n - len(b)


def offer(p, angle, g):
    if p.interiors or p.is_empty or len(p.exterior.coords) < 6:
        return
    xy = np.asarray(p.exterior.coords[:-1])
    a = ring(p, angle) * g
    size = np.ptp(a, axis=0)
    solid = p.area * g * g / np.prod(size)
    if solid < 0.78 or min(size) < 1.7 or len(a) > 150:
        return
    for signs in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        u = a * np.array(signs)
        origin = u.min(axis=0)
        s = u - origin
        offset = np.linalg.norm(s, axis=1).min()
        if not 0.18 < offset < min(2.7, min(size) * 0.42):
            continue
        t = side(s[:, 0], s[:, 1])
        lft = side(s[:, 1], s[:, 0])
        if not t or not lft:
            continue
        i, span, dy, x = t
        j, tall, dx, y = lft
        if (
            span < 0.32 * size[0]
            or tall < 0.32 * size[1]
            or x > size[0] * 0.57
            or y > size[1] * 0.57
        ):
            continue
        pt = (origin + [dx, dy]) * signs @ coord(angle).T / g + xy.mean(0)
        entry = context(p, (i, j), pt)
        if entry is None:
            continue
        q, n = entry
        if hazard(p, q, g):
            continue
        removed = (p - q).area * g * g
        added = (q - p).area * g * g
        if removed > 0.008 or not 0.025 < added < min(4.5, 0.13 * p.area * g * g):
            continue
        if n < 1:
            continue
        gap = p.hausdorff_distance(q) * g
        if gap < 0.12:
            continue
        d = np.array([[span / size[0], x / size[0], dy, x], [tall / size[1], y / size[1], dx, y]])
        feats = np.r_[
            np.sort(d, axis=0).ravel(),
            solid,
            n,
            offset,
            gap,
            added,
            abs(x - y),
            added / max(x * y, 0.01),
            min(size),
            max(size),
            len(a),
            len(a) - n,
        ]
        yield q, pt, feats


def feature_rows(p, rgb, g):
    a, _ = net.axis(p)
    if (
        p.interiors
        or len(p.exterior.coords) < 6
        or p.area / np.prod(np.ptp(ring(p, a), axis=0)) < 0.74
    ):
        return []
    _, axes = net.scene(p, rgb, g)
    out = []
    seed = net.mask(p, rgb.shape)
    # Compare the new corner with the visible roof and the strip immediately beyond.
    for q, pt, v in offer(p, axes[1], g):
        if not (0 <= pt[0] < rgb.shape[1] and 0 <= pt[1] < rgb.shape[0]):
            continue
        cut = net.mask(q, rgb.shape)
        change = (cut > 0) & (seed == 0)
        dilated = cv2.dilate(change.astype("uint8"), np.ones((7, 7), "uint8"))
        inside = (dilated > 0) & (seed > 0)
        outside = (dilated > 0) & (cut == 0)
        if not (inside.any() and outside.any() and change.any()):
            continue

        def avg(z):
            return np.median(rgb[z], axis=0)

        left, right, body = avg(inside), avg(outside), avg(change)
        d = np.linalg.norm
        out.append(
            (
                q,
                np.r_[
                    v,
                    axes[2:],
                    d(left - body),
                    d(right - body),
                    d(left - right),
                    abs(axes[1] - axes[0]),
                ],
            )
        )
    return out
