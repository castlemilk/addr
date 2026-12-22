"""Reconcile connected changes with original-pixel duplicates and genuine neighbours."""

import numpy as np
import shapely
from shapely import Polygon

from . import roof_connected_graft as graft
from .roof_extent_repairs import parts


def same_extent(p, other):
    # Only called on same-grid masks after pixel equality. Never borrow the matching outline.
    return (p & other).area >= 0.80 * (p | other).area and p.intersection(
        other
    ).area >= 0.95 * min(p.area, other.area)


def jagged(p, g):
    xy = np.asarray(p.simplify(0.05 / g).exterior.coords)
    xy = np.diff(xy, axis=0)
    d = xy[:, 0] + 1j * xy[:, 1]
    if np.any(abs(d) < 1.0e-8):
        return False
    bend = abs(np.angle(d / np.roll(d, 1), deg=True))
    # A single chamfer or two planes meeting at a deliberate angle is not a ragged arc.
    shallow = (bend < 45) & (bend > 3)
    return bool(np.any(shallow & np.roll(shallow, 1) & np.roll(shallow, -1)))


def consensus(p, arms, g):
    if not jagged(p, g) or p.interiors or any(q.equals(p) for q in arms):
        return p
    # Material and image-based fits are in the native frame. Suppress changes in their
    # disagreement zone. Keep the same uncertainty band on both sides of every corner.
    uncertainty = max(0.25, 2 * g) / g
    clip = shapely.union_all(arms).buffer(uncertainty, join_style="mitre", mitre_limit=2)
    region = shapely.difference(p, clip, grid_size=1.0e-6)
    little = [x for x in parts(region) if x.area * g * g < 1.0]
    # Avoid computing p - (p - x) on floating boundaries, which leaves hairline spikes.
    q = shapely.union_all(
        [shapely.intersection(p, clip, grid_size=1.0e-6), *little], grid_size=1.0e-6
    )
    if graft.hazard(p, q, g) or q.area < 0.8 * p.area or (p - q).area * g * g < 1.0:
        return p
    if q.minimum_clearance * g < 0.005 or (q - p).area * g * g > 0.0001:
        return p
    return q


def repair(case, rgb, forest, threshold, frame=None, neighbours=()):
    p = Polygon(*case["shapes"]["before"])
    others = tuple(n for n in neighbours if not same_extent(p, n))
    got, reason, rating = graft.repair(case, rgb, forest, threshold, frame, others)
    g = case["g"]
    if case["status"] == "linked eaves" and reason != "corner":
        arms = [Polygon(*case["shapes"][k]) for k in ("native", "cover")]
        got = consensus(p, arms, g)
        reason = "hold" if p.equals(got) else "connected recess"
    if graft.hazard(p, got, g, frame, others):
        return p, "hold", rating
    return got, reason, rating
