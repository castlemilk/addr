"""Recover only the part of a setback physically bracketed by two outward-facing arms."""

import cv2
import numpy as np
import shapely
from shapely import box

from . import roof_local_repair as trial
from .roof_connected_eaves import warp
from .roof_extent_repairs import parts


def openings(poly, unit):
    """Scan all four directions. A real recess has two concave ends on the same eave."""
    for i in range(4):
        mat = cv2.getRotationMatrix2D((0, 0), 90 * i, 1.0)
        inv = cv2.invertAffineTransform(mat)
        r = warp(poly, mat)
        xy = np.asarray(r.exterior.coords)[:-1]
        if not r.exterior.is_ccw:
            xy = xy[::-1]
        for j, a in enumerate(xy):
            b = xy[(j + 1) % len(xy)]
            if abs(b[1] - a[1]) * unit > 0.03 or (b[0] - a[0]) * unit < 0.85:
                continue
            u, v = xy[j - 1], xy[(j + 2) % len(xy)]
            if (abs(u[0] - a[0]) + abs(v[0] - b[0])) * unit > 0.06:
                continue
            depth = a[1] - max(u[1], v[1])
            if depth * unit < 0.60:
                continue
            # Stop at the original roof's outer limit, and retain both lips of the opening.
            domain = box(a[0], a[1] - 3 * depth, b[0], a[1])
            if r.intersection(domain).area * unit * unit > 0.01:
                continue
            yield warp(domain, inv), warp(box(a[0], max(u[1], v[1]), b[0], a[1]), inv)


def guarded(p, q, learned, a, g, status):
    if status != "setback":
        return q, status
    unit = g / np.linalg.norm(a[0, :2])
    cuts = []
    inv = cv2.invertAffineTransform(a)
    for area, throat in openings(warp(learned, a), unit):
        domain = warp(area, inv)
        door = warp(throat, inv)
        # A trim on the opposite side of the roof must never count towards this opening.
        for patch in parts(shapely.difference(p, q, grid_size=1.0e-6)):
            region = shapely.intersection(patch, domain, grid_size=1.0e-6)
            if region.area * g * g >= 0.6 and region.intersection(door).area > 0.28 * door.area:
                cuts.append(region)
    if cuts:
        result = shapely.difference(
            p, shapely.union_all(cuts, grid_size=1.0e-6), grid_size=1.0e-6
        )
        if trial.valid(p, result, g):
            return result, "two arms"
    return p, "exposed side"


def predict(p, g, d, offers, margin):
    shapes, reason = trial.outlines(p, g, d, offers, margin)
    q, status = guarded(p, shapes["after"], offers["learned"], d["matrix"], g, reason)
    shapes["first"] = shapes["after"]
    shapes["after"] = q
    return shapes, status
