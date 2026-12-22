"""A projection wider than its join needs a visible return on each exposed end."""

import numpy as np
from shapely.geometry import Polygon

from .roof_footprint_parts import parallel_runs
from .roof_level_support import mag
from .roof_missing_wings import unit


def ledge(runs, lo, hi, max_offset):
    """The *same* near eave must reach both the connector and the outer side."""
    tolerance = min(0.50, (hi - lo) * 0.25)
    valid = runs[
        (abs(runs[:, 2]) <= max_offset)
        & (runs[:, 0] <= lo + tolerance)
        & (runs[:, 1] >= hi - tolerance)
    ]
    if not len(valid):
        return None
    return float(valid[np.argmin(abs(valid[:, 2])), 2])


def returns(lines, ring, g):
    """Offsets from the seam. Missing evidence is different from a flush return."""
    ring = np.asarray(ring)
    a, b = ring[0], ring[-1]
    u = unit(b - a)
    v = u[::-1] * [1, -1]
    q = (ring - a) @ np.stack([u, v]).T * g
    lo, hi = q[:, 0].min(), q[:, 0].max()
    span = q[-1, 0]
    rails = parallel_runs(lines, a, u, v, g)
    limit = min(1.8, q[:, 1].max() * 0.30)
    left = ledge(rails, lo, 0, limit) if lo < -0.50 else 0.0
    right = ledge(rails, span, hi, limit) if hi > span + 0.50 else 0.0
    return [left, right]


def footprint(seed, ring, offsets, g):
    """Keep the exact shared boundary, including the small jog onto a side wall.

    A return that sits behind the old seam can turn down an existing side.
    Do not extend it unless the original side spans that entire distance.
    """
    if None in offsets or seed.interiors:
        return
    p = np.array(seed.exterior.coords[:-1])
    if not seed.exterior.is_ccw:
        p = p[::-1]
    ends = np.array(ring, dtype=float)
    i = int(np.argmin(mag(p - ends[0])))
    p = np.roll(p, -i, axis=0)
    if mag(p[:2] - ends[[0, -1]]).max() > 1e-6:
        return
    ends[[0, -1]] = p[:2]
    along = unit(p[1] - p[0])
    normal = along[::-1] * [1, -1]
    path = [*ends]
    # A measured inset pointing away from the old outline would leave
    # an unobserved gap. Defer rather than project through open ground.
    for side, delta in enumerate(offsets):
        if delta > 0.50:
            return
        if delta >= -0.12:
            continue
        delta = delta / g
        start, neighbor = (0, -1) if not side else (1, 2)
        d = p[neighbor] - p[start]
        if unit(d) @ normal > -0.994 or d @ normal > delta:
            return
        inner = p[start] + d * (delta / (d @ normal))
        if side == 0:
            path = [inner, path[1] + normal * delta, *path[2:]]
        else:
            path = [*path[:-2], path[-2] + normal * delta, inner]
    proposed = Polygon([*path, *p[2:]])
    if not proposed.is_valid or seed.difference(proposed).area > 1e-6:
        return
    added = proposed.difference(seed)
    if added.geom_type != "Polygon" or added.is_empty or added.interiors:
        return
    if added.area > Polygon(ring).area * 1.20:
        return
    return proposed
