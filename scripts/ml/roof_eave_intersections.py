"""Selective corner continuation from two incident sides, in native camera coordinates."""

from dataclasses import dataclass

import numpy as np
from shapely import Polygon
from shapely.geometry.polygon import orient

from . import roof_eave_gaps as gaps
from . import roof_visible_eaves as fit
from .roof_eave_pixels import norm, sections


@dataclass
class Corner:
    shape: Polygon
    patch: Polygon
    points: np.ndarray
    stats: np.ndarray


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def corners(p, g):
    if p.is_empty or not p.is_valid:
        return []
    xy = np.asarray(orient(p).exterior.coords)[:-1]
    if not 5 <= len(xy) <= 90:
        return []
    x = np.concatenate([xy, xy])
    d = np.roll(x, -1, axis=0) - x
    length = norm(d)
    u = d / np.maximum(length[:, None], 1e-8)
    theta = fit.bearing(p.simplify(0.24 / g))
    axis = abs(fit.wrap(fit.direction(d) - theta))
    turn = np.rad2deg(np.arccos(np.clip((np.roll(u, 1, axis=0) * u).sum(1), -1, 1)))
    result = []
    for i in np.flatnonzero(np.roll(length[: len(xy)], 1) * g >= 1.25):
        a = x[i]
        left = u[i - 1]
        for j in range(i + 1, i + min(9, len(xy) - 2)):
            right = u[j]
            den = cross(left, right)
            if length[j] * g < 1.25 or den < 0.93:
                continue
            # The new point must lie ahead of the first side and behind the second.
            ext = g * np.array([cross(x[j] - a, right), cross(left, x[j] - a)]) / den
            if min(ext) < 0.32 or max(ext) > 5.5:
                continue
            tip = a + left * ext[0] / g
            chain = x[i : j + 1]
            patch = Polygon(np.vstack([chain, tip]))
            if not patch.is_valid or patch.area * g * g < 0.2 or patch.area > 0.22 * p.area:
                continue
            q = Polygon(np.vstack([tip, x[j + 1 : i + len(xy)]]), p.interiors)
            if not q.is_valid or abs(q.area - p.area - patch.area) > 1e-5 or (p - q).area > 1e-6:
                continue
            t = turn[i : j + 1]
            lens = length[[i - 1, j]] * g
            angles = axis[[i - 1, j]]
            dev = abs(fit.wrap(fit.direction(tip - a) - theta))
            z = patch.area * g * g
            stats = [
                min(ext),
                max(ext),
                min(lens),
                max(lens),
                min(lens / ext),
                max(lens / ext),
                min(angles),
                max(angles),
                den,
                z / (ext[0] * ext[1]),
                z / (g * g * p.area),
                max(t),
                min(t),
                sum(t),
                np.sum(abs(t - 90) < 12),
                j - i,
                (q.length - p.length) * g,
                p.area / p.convex_hull.area,
                dev,
            ]
            result.append(
                Corner(q, patch, np.array([x[i - 1], a, tip, x[j], x[j + 1]]), np.array(stats))
            )
    return result


def features(options, rgb, g, pixels):
    if not options:
        return []
    coords = np.array([r.points for r in options])
    # Compare surviving eaves, both proposed sides and the shortcut across the corner.
    start = coords[:, [0, 1, 2, 3, 1]]
    spans = coords[:, [1, 2, 3, 4, 3]] - start
    normal = np.stack([spans[:, :, 1], -spans[:, :, 0]], axis=2) / norm(spans)[:, :, None]
    centres = (
        start[:, :, None, :]
        + np.linspace(0.1, 0.9, 6)[None, None, :, None] * spans[:, :, None, :]
    )
    points = centres.reshape(-1, 2)
    vec = sections(rgb, g, points, np.repeat(normal.reshape(-1, 2), 6, axis=0))
    score = pixels.predict_proba(vec)[:, 1].reshape(-1, 5, 6)
    support = score.mean(2)
    raw = vec.reshape(len(options), 5, 6, -1)
    delta = np.abs(raw[:, [0, 3], :, :2].mean(2) - raw[:, [1, 2], :, :2].mean(2))
    extras = np.column_stack(
        [
            support.min(1),
            support[:, :4].mean(1),
            support[:, 1:3].min(1),
            support[:, 1:3].max(1),
            support[:, 4],
            support[:, [0, 3]].min(1),
            support[:, [0, 3]].max(1),
            delta.min(1),
            delta.max(1),
            raw[:, 1:3, :, -4:].mean((1, 2)),
            score.std(2).mean(1),
        ]
    )
    return np.column_stack([[r.stats for r in options], extras])


def aligned(p, q, g):
    if p.equals(q):
        return False
    # Use a metric test, one native pixel of lateral drift over two metres.
    for option in gaps.proposals(p, g):
        if q.equals(option.proposal):
            return bool(2 * np.sin(max(option.support[3], option.support[6])) <= g)
    return False


def resolve(p, bridge, rgb, g, pixels, model, frame=None, neighbours=()):
    if aligned(p, bridge, g):
        return bridge, "straight"
    options = corners(p, g)
    if not options:
        return p, "no continuation"
    clf, threshold = model
    scores = clf.predict(features(options, rgb, g, pixels))
    for j in np.argsort(-scores):
        if scores[j] < threshold:
            break
        c = options[j]
        if c.stats[14] or (frame is not None and (c.patch - frame).area > 0.01):
            continue
        if any(c.patch.intersection(n).area > 1e-6 for n in neighbours):
            continue
        return c.shape, "corner"
    return p, "withheld"
