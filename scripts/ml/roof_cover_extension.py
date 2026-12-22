"""Additional review layer for a light-coloured cover extending past the end of a lower section."""

import cv2
import numpy as np
from shapely import Polygon

from .roof_wall_detector import context
from .roof_wall_sections import clearance


def extend(rgb, z, g, proposal, neighbours, seams=()):
    """Trace a connected strip of raised neutral material. Never infer building membership."""
    if (
        z is None
        or not proposal
        or neighbours is None
        or g <= 0
        or rgb.shape[:2] != z.shape
        or not np.isfinite(z).all()
    ):
        return
    outline = Polygon(proposal["outline"])
    patch = Polygon(proposal["part"])
    if not patch.is_valid or not outline.is_valid or patch.area * g * g < 12:
        return
    mask = np.zeros(z.shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(patch.exterior.coords).astype("i4")], 1)
    if not mask.any():
        return
    sample = z[mask > 0]
    level = float(np.median(sample))
    if level - np.percentile(z, 10) < 1.65 or np.mean(abs(sample - level) < 0.85) < 0.65:
        return
    red, green, blue = rgb.astype("f4").transpose(2, 0, 1)
    lum = (red + blue + green) / 3
    neutral = (
        (np.maximum.reduce([red, green, blue]) - np.minimum.reduce([red, green, blue]) < 36)
        & (blue > red - 8)
        & (green < blue + 7)
    )
    eligible = (abs(z - level) < 1.25) & (lum > 92) & neutral
    side = 2 * max(1, round(0.25 / g)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
    components = cv2.morphologyEx(eligible.astype("u1"), cv2.MORPH_CLOSE, kernel)
    components = cv2.morphologyEx(components, cv2.MORPH_OPEN, kernel)
    candidates = []
    for ring in cv2.findContours(components, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(ring) * g * g < 10.0:
            continue
        pts = cv2.approxPolyDP(ring, 0.25 / g, True).reshape(-1, 2)
        if len(pts) < 5 or min(pts.min(), (np.array(z.shape[::-1]) - 1 - pts).min()) * g < 1.5:
            continue
        strip = Polygon(pts)
        if not strip.is_valid or strip.interiors:
            continue
        overlap = strip.intersection(patch).area
        if overlap < 0.15 * patch.area or overlap < 0.2 * strip.area:
            continue
        delta = strip.difference(outline)
        if delta.geom_type != "Polygon" or not 6 < delta.area * g * g < min(
            52, 0.80 * patch.area * g * g
        ):
            continue
        if delta.interiors or delta.area / delta.convex_hull.area < 0.63:
            continue
        if strip.difference(patch.buffer(9 / g)).area > 1e-5:
            continue
        near = context(outline, [dict(ring=pts)], g, neighbours)
        if clearance(outline, pts, g, near, seams) != "clear":
            continue
        outside = np.zeros_like(mask)
        cv2.fillPoly(outside, [np.rint(delta.exterior.coords).astype("i4")], 1)
        votes = eligible[outside > 0]
        if not votes.size or votes.mean() < 0.80:
            continue
        # Test the drop beyond the exposed edge. A level driveway must not qualify.
        radius = 2 * round(1.1 / g) + 1
        around = cv2.dilate(outside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius)))
        cv2.fillPoly(
            around,
            [
                np.rint(outline.exterior.coords).astype("i4"),
            ],
            0,
        )
        fringe = z[(around > 0) & (outside == 0)]
        if fringe.size == 0 or np.mean(fringe < level - 1.25) < 0.35:
            continue
        merged = outline.union(strip)
        if merged.geom_type != "Polygon" or not merged.is_valid or merged.interiors:
            continue
        candidates.append(
            dict(
                outline=list(merged.exterior.coords),
                part=list(delta.exterior.coords),
                support=float(votes.mean()),
                area=delta.area * g * g,
                review=True,
                level="unverified",
                source="connected cover",
            )
        )
    if len(candidates) == 1:
        return candidates[0]


def agreement(earlier, top):
    """Preserve a previous review option only when independently top-ranked on the same footprint."""
    if not earlier or not top or not top.get("physical") or top.get("clearance") != "clear":
        return
    a = Polygon(earlier["part"])
    b = Polygon(top["part"])
    if a.intersection(b).area >= 0.95 * max(a.area, b.area):
        return earlier
