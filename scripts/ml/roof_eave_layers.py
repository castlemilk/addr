"""Projection-preserving roof partitions and local edge repairs in source pixels."""

from dataclasses import dataclass

import numpy as np
from shapely import Polygon
from shapely.geometry.polygon import orient

from .roof_eave_ownership import probes
from .roof_level_support import mag, sample
from .roof_missing_wings import unit


@dataclass
class Section:
    # Counterclockwise in pixel coordinates. The last side is the contact.
    arc: np.ndarray
    patch: Polygon
    other: Polygon


def ccw(p):
    return np.array(orient(p, 1).exterior.coords[:-1])


def splits(p, g):
    """Extend each side of a recess to its first intersection, never through a courtyard."""
    if not isinstance(p, Polygon) or p.is_empty or not p.is_valid or p.interiors:
        return []
    pts = ccw(p.simplify(0.065 / g))
    if len(pts) < 5 or len(pts) > 80:
        return []
    out = []
    seen = set()
    for j, pt in enumerate(pts):
        prev = pts[j - 1]
        nxt = pts[(j + 1) % len(pts)]
        a = pt - prev
        b = nxt - pt
        if a[0] * b[1] - a[1] * b[0] >= -0.48 * mag(a) * mag(b):
            continue
        for sign in [1, -1]:
            x = pts[(j + sign * np.arange(len(pts))) % len(pts)]
            if mag(x[0] - x[-1]) * g < 0.45:
                continue
            u = unit(x[0] - x[-1])
            v = u[::-1] * [-1, 1]
            dist = (x - pt) @ v
            edges = np.where(
                ((dist[:-1] <= 1e-6) & (dist[1:] >= -1e-6))
                | ((dist[:-1] >= -1e-6) & (dist[1:] <= 1e-6))
            )[0]
            best = None
            for i in edges:
                if i == 0 or abs(dist[i] - dist[i + 1]) < 1e-6:
                    continue
                f = np.clip(dist[i] / (dist[i] - dist[i + 1]), 0, 1)
                end = x[i] + f * (x[i + 1] - x[i])
                length = (end - pt) @ u * g
                if length > 0.001 and (best is None or length < best[0]):
                    best = (length, i, end)
            if best is None or not 1.0 <= best[0] <= 25:
                continue
            length, i, end = best
            arc1 = np.vstack([x[: i + 1], end])
            arc2 = np.vstack([end, x[i + 1 :], pt])
            for arc, other in [(arc1, arc2), (arc2, arc1)]:
                arc = arc[::sign]
                arc = arc[np.r_[True, mag(np.diff(arc, axis=0)) > 1e-5]]
                if len(arc) < 3:
                    continue
                patch = Polygon(arc)
                if (
                    not patch.is_valid
                    or not 1.3 <= patch.area * g * g
                    or patch.area > p.area * 0.49
                ):
                    continue
                core = Polygon(other)
                if not core.is_valid or abs(core.area + patch.area - p.area) > 0.03 * p.area:
                    continue
                if patch.difference(p).area > patch.area * 0.025:
                    continue
                code = tuple(np.round(np.r_[patch.bounds, patch.area], 2))
                if code in seen:
                    continue
                seen.add(code)
                out.append(Section(arc, patch, core))
    return out


def describe(rgb, g, items):
    """Contrast across a join, both ends, remaining rim and inside of both sheets."""
    if not items:
        return np.empty((0, 0))
    arcs = [z.arc for z in items]
    seams = np.array([[r[0], r[-1]] for r in arcs])
    dx = seams[:, 1] - seams[:, 0]
    u = unit(dx)
    v = u[:, ::-1] * [1, -1]
    width = mag(dx) * g
    geom = []
    for i, (z, r) in enumerate(zip(items, arcs, strict=True)):
        a = z.patch.area * g * g
        extent = ((r - r[0]) @ v[i]) * g
        along = ((r - r[0]) @ u[i]) * g
        geom.append(
            [
                width[i],
                a / width[i],
                a / (a + z.other.area * g * g),
                extent.max(),
                extent.min(),
                a / max(0.01, extent.max() * np.ptp(along)),
                max(0, -along.min()),
                max(0, along.max() - width[i]),
                np.abs(unit(r[1] - r[0]) @ u[i]),
                np.abs(unit(r[-2] - r[-1]) @ u[i]),
            ]
        )
    pts = seams[:, 0, None, :] + np.linspace(0.08, 0.92, 17)[None, :, None] * dx[:, None, :]
    depth = np.array([0.25, 0.52, 0.85, 1.25, 1.8])
    grid = pts[:, :, None, :] + np.r_[-depth[::-1], depth][:, None] * v[:, None, None, :] / g
    values = sample(rgb, grid)
    change = values[:, :, 5:] - values[:, :, :5][:, :, ::-1]
    features = [
        np.asarray(geom),
        mag(change).mean(1),
        mag(change.mean(1)),
        mag(change - change.mean(3, keepdims=True)).mean(1),
    ]
    for h in [values[:, :, :5], values[:, :, 5:]]:
        lum = h.mean(3)
        features.extend(
            [
                h.mean((1, 2)),
                h.std((1, 2)),
                lum.std(1).mean(1),
                lum.std(2).mean(1),
                (h[:, :, :, 1] - np.maximum(h[:, :, :, 0], h[:, :, :, 2]) > 0.02).mean((1, 2)),
            ]
        )
    seam = probes(rgb, seams, g)
    rim = probes(rgb, arcs, g)
    return np.column_stack([*features, seam, rim, seam[:, :12] - rim[:, :12]]).astype("f4")


def notch_features(rgb, g, items):
    """Contrast a kink with the proposed straight span, including the two flanking directions."""
    arcs = [a[1:-1] for a in items]
    line = np.array([[z[0], z[-1]] for z in arcs])
    before = probes(rgb, arcs, g)
    after = probes(rgb, line, g)
    geometry = []
    for a in items:
        u = unit(a[-2] - a[1])
        v = u[::-1] * [1, -1]
        angles = [unit(a[1] - a[0]) @ u, unit(a[-1] - a[-2]) @ u]
        x = (a[1:-1] - a[1]) @ u * g
        y = (a[1:-1] - a[1]) @ v * g
        geometry.append([min(angles), max(angles), x[-1], -y.min(), np.min(np.diff(x)) / x[-1]])
    return np.column_stack([geometry, before, after, after - before]).astype("f4")


def notches(p, g):
    """Candidate interior nicks across a run. Keep both trusted end corners stationary."""
    if p.interiors:
        return []
    xy = ccw(p)
    n = len(xy)
    items = []
    for j in range(n):
        for count in range(2, min(n - 2, 7)):
            arc = xy[(j + np.arange(count + 3)) % n]
            a, b = arc[1], arc[-2]
            w = mag(b - a) * g
            if w < 1.1 or w > 10:
                continue
            u = unit(b - a)
            v = u[::-1] * [1, -1]
            x = (arc[1:-1] - a) @ u * g
            y = (arc[1:-1] - a) @ v * g
            if y.max() > 0.015 or not 0.25 < -y.min() < 1.9 or min(np.diff(x)) < -0.16:
                continue
            if max(u @ unit(a - arc[0]), u @ unit(arc[-1] - b)) < 0.94:
                continue
            if min(u @ unit(a - arc[0]), u @ unit(arc[-1] - b)) < -0.25:
                continue
            patch = Polygon(arc[1:-1])
            if not patch.is_valid or not 0.30 < patch.area * g * g < 6:
                continue
            if patch.intersection(p).area * g * g > 0.001:
                continue
            q = Polygon(xy[(j + 1 + np.arange(count, n + 1)) % n])
            if q.is_valid and abs(q.area - p.area - patch.area) * g * g < 0.002:
                items.append((arc, q))
    return items
