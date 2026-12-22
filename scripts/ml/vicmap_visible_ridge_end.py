"""Locate the exposed end opposite a canopy correction on the original aerial."""

import numpy as np
from shapely.geometry import LineString, Point

from . import vicmap_ridge_continuation as canopy
from . import vicmap_ridge_stops as stops


def scan(frame, stop_photo, weights, lines, slot, end):
    """Keep the axis fixed. Look for a transverse eave on both faces, clear of junctions."""
    line = lines[slot]
    if line["kind"] != "ridge" or len(line["points"]) != 2:
        return None
    path = canopy.path(line)
    o = path[end] * frame.g
    axis = o - path[1 - end] * frame.g
    length = np.linalg.norm(axis)
    if length < 3.0 or not frame.roof.contains(Point(o)):
        return None
    u = axis / length
    hits = canopy.distances_on_ray(o, u, frame.roof.boundary, 1.8)
    if not hits or not 0.24 <= hits[0] <= 1.65:
        return None
    gap = hits[0]
    landing = o + gap * u
    if (landing / frame.g < 3).any() or (landing / frame.g > frame.size - 4).any():
        return None
    ray = LineString([o, landing])
    if any(
        ray.distance(LineString(canopy.path(q) * frame.g)) < 0.30
        for i, q in enumerate(lines)
        if i != slot
    ):
        return None
    delta = landing - frame.edges[:, 0]
    dist = np.abs((delta * frame.outward).sum(1))
    along = (delta * frame.axes).sum(1)
    edge_ids = np.flatnonzero(
        (dist < 0.20)
        & (frame.lengths >= 1.6)
        & (along > 0.30)
        & (along < frame.lengths - 0.30)
        & (frame.outward @ u > 0.87)
    )
    if not len(edge_ids):
        return None
    edge = edge_ids[np.argmin(dist[edge_ids])]
    tangent = frame.axes[edge]
    offsets = np.linspace(-0.86, 0.86, 11)
    ds = np.arange(0, gap + 0.041, 0.08)
    strip = o + ds[:, None, None] * u + offsets[None, :, None] * tangent
    inner, outer = strip - 0.18 * u, strip + 0.18 * u
    a = canopy.sample(frame.light, inner / frame.g)
    b = canopy.sample(frame.light, outer / frame.g)
    free = (
        np.maximum(
            canopy.sample(frame.foliage, outer / frame.g),
            canopy.sample(frame.foliage, inner / frame.g),
        )
        < 0.5
    )
    # Lanes on both roof faces must cross the same edge with the same contrast polarity.
    change = b - a
    sign = np.sign(np.median(change, axis=1))[:, None]
    left, right = np.median((sign * change)[:, :5], 1), np.median((sign * change)[:, -5:], 1)
    contrast = np.maximum(0.0, np.minimum(left, right))
    clear = (free[:, :5].sum(1) >= 3) & (free[:, -5:].sum(1) >= 3)
    contrast[~clear] = 0.0
    if max(contrast) < 0.025:
        return None
    old_scores, _ = stops.scan(
        stop_photo, [path[[1 - end, end]]], [stops.KINDS.index("ridge")], weights
    )
    confidence = np.clip(np.interp(ds, stops.STATIONS, old_scores[0]), 0, 1)
    # The strongest photographic edge must also be supported by the independent endpoint model.
    j = int(np.argmax(contrast * confidence))
    if ds[j] < 0.24:
        return None
    return dict(
        end=end,
        oldTip=path[end].tolist(),
        tip=((o + ds[j] * u) / frame.g).round(6).tolist(),
        distanceM=float(ds[j]),
        bilateralContrast=float(contrast[j]),
        stopScore=float(confidence[j]),
        changeInStopScore=float(confidence[j] - confidence[0]),
        outlineGapM=float(gap),
    )


def accepted(candidate, rule):
    return bool(
        candidate
        and candidate["bilateralContrast"] >= rule["contrast"]
        and candidate["stopScore"] >= rule["score"]
        and candidate["changeInStopScore"] >= rule["gain"]
    )
