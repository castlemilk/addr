"""Complete both ends of a proposed run in one image frame. Preserve genuine step changes."""

import numpy as np
import shapely
from shapely import Polygon

from .roof_connected_corners import coord
from .roof_connected_route import hazard
from .roof_extent_repairs import parts


def envelope(p, q, g, axes, frame=None, others=()):
    if p.equals(q) or p.interiors or axes[3] < 0.75 or axes[2] < 0.90:
        return q
    # External support lines in the aerial bearing. Neither the old mask nor the recovered
    # corner may be cut. If a real step survives, keep the local action alone.
    base = coord(axes[1])
    xy = np.asarray(q.exterior.coords[:-1])
    center = xy.mean(0)
    cloud = (np.vstack([xy, np.asarray(p.exterior.coords)]) - center) @ base
    lo, hi = cloud.min(0), cloud.max(0)
    corners = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])
    proposal = Polygon(corners @ base.T + center)
    if hazard(p, proposal, g, frame, others) or q.area < 0.94 * proposal.area:
        return q
    if proposal.hausdorff_distance(q) * g > 0.35 or (q - proposal).area * g * g > 1.0e-5:
        return q
    return proposal


def pocket(p, cover, native, g, margin):
    if p.interiors or cover.equals(p) or native.equals(p):
        return p
    band = cover.buffer(margin / g, join_style="mitre", mitre_limit=2)
    raw = shapely.difference(p, band, grid_size=1.0e-6)
    # A contiguous step is supported as a unit, including weak parts of the same return.
    # Keep a veto on independent bays with no corroboration from the image model.
    keep = [x for x in parts(raw) if x.area * g * g < 1.0 or (x - native).area < 0.35 * x.area]
    q = shapely.union_all(
        [shapely.intersection(p, band, grid_size=1.0e-6), *keep], grid_size=1.0e-6
    )
    if (
        hazard(p, q, g)
        or q.area < 0.8 * p.area
        or (p - q).area * g * g < 1.0
        or q.minimum_clearance * g < 0.005
    ):
        return p
    return q


def project(case, raw, margin, context=(None, ())):
    p = Polygon(*case["shapes"]["before"])
    q = Polygon(*raw["result"])
    g = case["g"]
    if raw["status"] == "corner":
        frame, others = context
        return envelope(p, q, g, case["fit"]["axes"], frame, others)
    if raw["status"] == "connected recess" and margin is not None:
        cover, native = [Polygon(*case["shapes"][t]) for t in ["cover", "native"]]
        trial = pocket(p, cover, native, g, margin)
        if not trial.equals(p):
            return trial
    return q
