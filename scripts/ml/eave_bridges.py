"""Detect a local interruption without imposing a rectangle on the whole footprint."""

import numpy as np
from shapely import Polygon

from .occluded_quadrant import norm
from .roof_corner_anchors import spans


def offers(p, g):
    v, t, n, d = spans(p)
    m = len(v)
    if m < 7:
        return
    # For each incident eave, align directed chord candidates with *both* flanks.
    # Work in the chord frame. Positive depth points inside the existing outline.
    i, h = np.meshgrid(np.arange(m), np.arange(3, min(27, m - 2)))
    i, h = i.flatten(), h.flatten()
    j = (i + h) % m
    delta = v[j] - v[i]
    length = norm(delta)
    unit = delta / length.clip(0.01)[:, None]
    agreement = np.minimum((t[i - 1] * unit).sum(1), (t[j] * unit).sum(1))
    ok = (
        (agreement > 0.89)
        & (length * g > 1.0)
        & (length * g < 18)
        & (d[i - 1] * g > 0.24)
        & (d[j] * g > 0.24)
    )
    for start, k, end, axis, dist, agree in zip(
        i[ok], h[ok], j[ok], unit[ok], length[ok], agreement[ok], strict=True
    ):
        ids = np.arange(start, start + k + 1) % m
        points = v[ids]
        xy = (points - points[0]) @ np.stack([axis, axis[::-1] * [-1, 1]], 1) * g
        a, z = xy.T
        maximum = max(z)
        if not 0.28 < maximum < 4 or min(z) < -0.07:
            continue
        span = dist * g
        step = np.diff(xy, axis=0)
        dx, dy = abs(step).T
        speed = norm(step)
        if a.min() < -0.22 or a.max() > span + 0.22:
            continue
        support = np.array([d[start - 1], d[end]]) * g
        path = speed.sum()
        # An actual return often has two perpendicular sides and a flat centre.
        vertical = dy * (dx < 0.23 * dy)
        diagonal = 2 * dx * dy / np.maximum(0.001, speed**2)
        yaw = step / np.maximum(0.001, speed[:, None])
        turns = 1 - (yaw[1:] * yaw[:-1]).sum(1)
        average = (z[1:] + z[:-1]) * 0.5
        normal = axis[::-1] * [-1, 1]
        offset = np.abs(np.array([v[start - 1] - v[start], v[(end + 1) % m] - v[end]]) @ normal) * g
        # True interior openings and multi-wing footprints stay intact.
        q = Polygon(v[(np.arange(m - k + 1) + end) % m], p.interiors)
        if not q.is_valid:
            continue
        area = (q - p).area * g * g
        if area < 0.22 or area > min(36, 0.36 * p.area * g * g) or (p - q).area * g * g > 0.006:
            continue
        if (q - p).geom_type != "Polygon":
            continue
        x = dict(
            agreement=agree,
            slip=offset.max(),
            along=span,
            depth=maximum,
            rate=maximum / span,
            left=min(support),
            right=max(support),
            stub=min(support) / span,
            ratio=path / span,
            rough=np.sum(dy) / maximum,
            displaced=np.sum(dx) / span,
            returnHeight=max(vertical),
            returns=sum(vertical) / maximum,
            plateau=sum(dx * (dy < 0.22 * dx) * (average > 0.6 * maximum)) / span,
            angle=diagonal @ speed / path,
            corner=turns.max(),
            radius=np.mean(turns),
            top=area / (maximum * span),
            jagged=np.sum(np.abs(np.diff(diagonal))),
            portion=area / (p.area * g * g),
            largest=max(speed) / path,
            shortest=min(speed) / path,
        )
        yield q, {k: round(float(value), 6) for k, value in x.items()}
