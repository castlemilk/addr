"""Restore an interrupted eave only between two independently aligned flanks.

All lengths are metres. Input and output geometry use the original image frame.
The classifier compares the old path with a straight continuation, including
recesses, neighbouring roofs and overhangs as competing explanations.
"""

from dataclasses import dataclass

import numpy as np
from shapely.geometry import Polygon

from .roof_association import in_frame
from .roof_canopy import greenery
from .roof_interior_valleys import logits
from .roof_level_support import edge_support, mag, sample, segments
from .roof_missing_wings import unit


@dataclass
class Break:
    outline: Polygon
    path: np.ndarray
    fill: bool
    width: float
    depth: float
    area: float
    structured: bool


def options(p, rgb, g):
    if (
        not np.isfinite(g)
        or g <= 0
        or p.geom_type != "Polygon"
        or p.is_empty
        or not p.is_valid
        or p.interiors
    ):
        return
    a = np.asarray(p.exterior.coords[:-1])
    if len(a) < 7 or not in_frame(a, rgb):
        return
    if not p.exterior.is_ccw:
        a = a[::-1]
    d = np.roll(a, -1, axis=0) - a
    lengths = mag(d) * g
    if lengths.min() <= 1e-5:
        return
    u = unit(d)
    # Find collinear fragments with the same sense, on any side of the ring.
    for i in np.flatnonzero(lengths >= 0.35):
        end = (i + np.arange(3, min(15, len(a) - 2))) % len(a)
        keep = (lengths[end] >= 0.35) & ((u[end] @ u[i]) > 0.976)
        for j in end[keep]:
            k = (j - i) % len(a)
            ring = np.roll(a, -i, axis=0)
            path = ring[: k + 2]
            forward = unit(path[-1] - path[0])
            normal = forward[::-1] * [-1, 1]
            x = (path - path[0]) @ forward * g
            y = (path - path[0]) @ normal * g
            if (
                max(abs(y[1]), abs(y[-2])) > min(0.28, 0.035 * x[-1])
                or min(u[i] @ forward, u[j] @ forward) < 0.978
            ):
                continue
            w = x[-2] - x[1]
            if not 1.2 <= w <= 21 or x[-1] < 4 or min(np.diff(x)) < -0.42:
                continue
            depth = max(abs(y[2:-2]))
            if (
                not 0.65 <= depth <= 6
                or min(lengths[i], lengths[j]) < 0.35
                or w > 5 * (lengths[i] + lengths[j])
            ):
                continue
            v = np.sign(y[np.argmax(abs(y))])
            if min(y[2:-2] * v) < 0.12:
                continue
            # Keep both endpoints of the interruption even when the flanks
            # disagree by a fraction of a pixel. No changes outside the gap.
            poly = Polygon(np.vstack([ring[:2], ring[k:]]))
            if not poly.is_valid or poly.interiors:
                continue
            area = (poly.area - p.area) * g * g * v
            if area < 0.65 or area > min(0.30 * p.area * g * g, 80):
                continue
            if (p.difference(poly) if v > 0 else poly.difference(p)).area * g * g > 0.001:
                continue
            # Check the first segment of each return. Two square turns are a
            # plausible courtyard or a wing even if the courtyard is dark.
            legs = np.array([path[2] - path[1], path[-3] - path[-2]])
            structured = min((unit(legs) @ normal) * v) > 0.94
            yield Break(
                poly, path, bool(v > 0), float(w), float(depth), float(area), bool(structured)
            )


def image_clues(b, rgb, g, lines):
    """Compare full colour, normalised colour and edge support on both paths."""
    path = b.path
    chord = path[[-2]] - path[1]
    forward = unit(chord[0])
    inward = forward[::-1] * [-1, 1]
    t = np.linspace(0.04, 0.96, 29)
    straight = path[1] + chord * t[:, None]
    old = path[1:-1]
    lengths = mag(np.diff(old, axis=0))
    total = np.r_[0, lengths.cumsum()]
    along = np.column_stack([np.interp(t * total[-1], total, c) for c in old.T])
    dirs = unit(np.diff(old, axis=0))[:, ::-1] * [-1, 1]
    normal = dirs[np.searchsorted(total[1:], t * total[-1])]

    def profile(xy, n):
        band = np.array([-1.25, -0.68, -0.38, -0.20, 0.20, 0.38, 0.68, 1.25])
        z = sample(rgb, xy[:, None] + band[:, None] * n[:, None] / g)
        lum = z.mean(-1)
        chroma = z / (0.12 + lum[..., None])
        result = []
        for view in (z, chroma):
            edge = mag(view[:, 4:6].mean(1) - view[:, 2:4].mean(1))
            result.extend([edge.mean(), np.median(edge), (edge > 0.22).mean()])
        for sl in (slice(0, 4), slice(4, 8)):
            light = lum[:, sl]
            result.extend(
                [light.mean(), light.std(), (light < 0.22).mean(), greenery(z[:, sl]).mean()]
            )
        return np.asarray(result)

    a = profile(straight, np.broadcast_to(inward, straight.shape))
    c = profile(along, normal)
    support = edge_support(lines, path, g, tolerance_m=0.32)
    continuous = edge_support(lines, path[[1, -2]], g, tolerance_m=0.32)[0]
    old_support = np.average(support[1:-2], weights=lengths)
    # Only compare geometry to actual eaves, never use a vertex index,
    # vertex count, group, file identity or benchmark perturbation size.
    back = (along - straight) @ inward
    cover = sample(
        rgb,
        straight[:, None] + inward * (back[:, None, None] * np.linspace(0.10, 0.90, 7)[:, None]),
    )
    lum = cover.mean(-1)
    return np.r_[
        a,
        c,
        a - c,
        continuous,
        min(support[0], support[-2]),
        max(support[0], support[-2]),
        old_support,
        min(support[1], support[-3]),
        max(support[1], support[-3]),
        continuous - old_support,
        greenery(cover).mean(),
        (lum < 0.22).mean(),
        lum.std(),
        float(b.fill),
    ].astype("f4")


def continuous_coverage(row):
    # Three colour profiles of fourteen values precede edge support.
    return row[42]


def assess_breaks(p, rgb, g, model, *, neighbours=(), seams=(), scope="roof"):
    """A neighbour or protected seam may veto a change, never authorise it."""
    from shapely.geometry import LineString

    if scope != "roof":
        return
    choices = list(options(p, rgb, g))
    if not choices:
        return
    # Adjacent hypotheses can share a return. A low score for the wing
    # cannot give a competing gap permission to erase its protected edge.
    fixed = [LineString(b.path[1:-1]) for b in choices if b.structured]
    lines = segments(rgb, g)
    if not len(lines):
        return
    rows = np.stack([image_clues(b, rgb, g, lines) for b in choices])
    scores = logits(rows, model["weights"])
    safe = []
    for b, row, score in zip(choices, rows, scores, strict=True):
        direction = "fill" if b.fill else "trim"
        if b.structured or score <= model["threshold"][direction]:
            continue
        affected = LineString(b.path[1:-1])
        if any(affected.intersection(edge).length > 1.0e-6 for edge in fixed):
            continue
        patch = p.symmetric_difference(b.outline)
        if any(patch.distance(obj) * g < 0.25 for obj in neighbours):
            continue
        if any(affected.distance(s) * g < 0.40 or patch.distance(s) * g < 0.40 for s in seams):
            continue
        # Triage only. A survey match is never human approval.
        review = []
        if row[-3] >= 0.5:
            review.append("dark area")
        if row[-4] >= 0.5:
            review.append("vegetation")
        if continuous_coverage(row) < 0.2:
            review.append("little visible eave")
        safe.append(
            (
                b.outline,
                dict(
                    route="restore" if b.fill else "trim",
                    review=review,
                    span=b.width,
                    area=b.area,
                    depth=b.depth,
                    score=float(score),
                    greenery=float(row[-4]),
                    dark=float(row[-3]),
                    path=b.path[1:-1].tolist(),
                ),
            )
        )
    if len(safe) == 1:
        return safe[0]
