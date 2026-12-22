"""Local changes only. Independent agreement can remove an intrusion, never a whole contour."""

import numpy as np
from shapely import Polygon
from shapely.ops import unary_union

from . import roof_connected_corners as corner
from .roof_connected_route import hazard
from .roof_extent_repairs import parts


def cut(p, arms, g):
    if p.interiors or any(a.equals(p) for a in arms):
        return p
    # A real visible corner in any fit vetoes removal. Keep a two-pixel ambiguity band.
    evidence = unary_union(arms)
    region = p - evidence.buffer(max(0.25, 2 * g) / g, join_style="mitre", mitre_limit=2)
    large = [v for v in parts(region) if v.area * g * g >= 1.0]
    if not large:
        return p
    delta = unary_union(large)
    q = p - delta
    if hazard(p, q, g) or q.area < 0.80 * p.area:
        return p
    return q


def link(p, q, g, theta):
    # Fit the short damaged return using the two strongest adjacent rays. A predicted box
    # cannot move the other end of the building, or remove any existing point.
    xy = np.asarray(q.exterior.coords[:-1])
    a = np.asarray(p.exterior.coords[:-1])
    i = np.argmax(np.linalg.norm(xy[:, None] - a[None, :], axis=2).min(axis=1))
    basis = corner.coord(theta)
    xy = np.roll(xy, -i, axis=0)
    anchor = xy[0].copy()
    v = (xy - anchor) @ basis * g
    # Pass through the existing eave endpoints, extending each straight run to its partner.
    c = np.zeros(2)
    axes = []
    for j in (1, -1):
        k = int(np.argmax(abs(v[j])))
        axes.append(k)
        end = j
        while abs(end) < len(v) - 2:
            point = v[end + j]
            if abs(point[1 - k] - v[j, 1 - k]) > 0.28 or abs(point[k]) <= abs(v[end, k]):
                break
            end += j
        c[1 - k] = v[end, 1 - k]
    if axes[0] == axes[1] or np.linalg.norm(c) > 0.32:
        return q
    # Take the smallest envelope across each ray in the current image axes.
    lo, hi = v.min(0), v.max(0)
    tips = np.where(abs(lo) < abs(hi), lo, hi)
    if np.max(abs(tips)) > 0.30:
        return q
    xy[0] = anchor + tips @ basis.T / g
    trial = Polygon(xy)
    if hazard(p, trial, g):
        return q
    # Tiny backtracking at the embedded step can fold the polygon. Keep the unmodified ray.
    if (p - trial).area * g * g > 0.008 or (trial - q).area * g * g > 0.25:
        return q
    return trial


def choose(p, rgb, g, forest, threshold, frame=None, neighbours=()):
    opts = corner.feature_rows(p, rgb, g)
    if not opts:
        return p, 0.0
    scores = forest.predict_proba(np.asarray([v for q, v in opts]))[:, 1]
    i = int(np.argmax(scores))
    q, x = opts[i]
    score = float(scores[i])
    # Real square setbacks are common. Require both rays to be supported and the new
    # corner to resemble the inside more than the outside, independent of the score.
    if score < threshold or x[0] < 0.5 or x[-5] < 0.55 or x[-4] >= x[-3]:
        return p, score
    _, axes = corner.net.scene(p, rgb, g)
    result = link(p, q, g, axes[1])
    if hazard(p, result, g, frame, neighbours):
        return p, score
    return result, score


def repair(case, rgb, forest, threshold, frame=None, neighbours=()):
    p = Polygon(*case["shapes"]["before"])
    g = case["g"]
    q, rating = choose(p, rgb, g, forest, threshold, frame, neighbours)
    if not p.equals(q):
        return q, "corner", rating
    if case["status"] == "linked eaves":
        arms = [Polygon(*case["shapes"][k]) for k in ("cover", "native", "joint")]
        q = cut(p, arms, g)
        if not p.equals(q) and not hazard(p, q, g, frame, neighbours):
            return q, "confirmed cut", rating
    # Apparent translations and choices which replace a footprint by its top both
    # need independent positional evidence. Retain them as measured review layers.
    if (
        case["status"] == "registered"
        and case["fit"]["correlation"] > 0
        and case["shapes"]["registered"] == case["shapes"]["after"]
    ):
        return Polygon(*case["shapes"]["registered"]), "translation", rating
    return p, "hold", rating
