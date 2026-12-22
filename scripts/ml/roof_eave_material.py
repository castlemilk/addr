"""Verify an unbroken single-wall eave with a separate colour-based rectangle fit."""

import cv2
import numpy as np
from shapely import Polygon

from . import roof_eave_review as rank
from . import roof_lower_sections as aerial


def appearance(p, rgb, g):
    """Estimate tone away from gutters. Retain the colour ratios across a cast shadow."""
    mask = np.zeros(rgb.shape[:2], "u1")
    cv2.fillPoly(mask, [np.rint(p.exterior.coords).astype("i4")], 1)
    size = 2 * max(1, round(0.35 / g)) + 1
    pixels = rgb[cv2.erode(mask, np.ones((size, size), "u1")) != 0]
    if len(pixels) < 64:
        return
    median = np.median(pixels, axis=0)
    if not np.isfinite(median).all() or median.mean() < 42:
        return
    return median / median.sum(), median.mean(), pixels.mean(1).std()


def compare(p, rgb, g, candidates, threshold):
    # Requiring a second detector on the *same* wall prevents a step on the
    # other side of a patio from being credited to the proposed extension.
    pool = [
        q
        for q in candidates
        if q["run"] < 0.60 and q["score"] >= threshold and rank.sound(q, candidates)
    ]
    if not pool:
        return
    primary = appearance(p, rgb, g)
    if not primary:
        return
    choices = aerial.offers(p, rgb, g)
    winners = []
    for q in pool:
        tile = Polygon(q["part"])
        other = appearance(tile, rgb, g)
        if not other:
            continue
        delta = np.linalg.norm(primary[0] - other[0])
        ratio = other[1] / primary[1]
        if (
            delta > 0.045
            or not 0.65 < ratio < 1.35
            or other[2] > 32
            or max(primary[2], other[2]) > 47
        ):
            continue
        align = max(
            (
                tile.intersection(b).area / tile.union(b).area
                for i, v, _ in choices
                if i == q["edge"] and (b := Polygon(v)).is_valid
            ),
            default=0.0,
        )
        if align < 0.80:
            continue
        winners.append((q, align, delta))
    if len(winners) != 1:
        return
    q, fit, diff = winners[0]
    return dict(
        outline=q["outline"],
        part=q["part"],
        edge=q["edge"],
        source="continuous eave",
        support="aerial and height",
        level="unverified",
        review=True,
        score=q["score"],
        colourDistance=float(diff),
        edgeOverlap=float(fit),
    )


def select(p, rgb, g, candidates, threshold, prior, separate):
    if prior and prior.get("parts"):
        return None
    extension = rank.continuation(p, candidates, threshold, prior, separate)
    if extension or prior or separate:
        return extension
    return compare(p, rgb, g, candidates, threshold)


def propose(p, rgb, g, models, **context):
    """Reuse the same measured lines across the two checks."""
    for key in ("neighbours", "seams"):
        if context.get(key) is not None:
            context[key] = tuple(context[key])
    base, weights, threshold = models
    result = rank.previous.propose(p, rgb, g, base, **context)
    if (
        not result
        or result.get("accepted")
        or result.get("footprintReview")
        or context.get("incomplete")
        or context.get("protected")
        or context.get("scope", "footprint") != "footprint"
        or context.get("neighbours") is None
        or context.get("surface") is None
    ):
        return result
    z = rank.runs.wall.grid(
        rgb, g, context["surface"], context.get("origin", (0.0, 0.0)), context.get("spacing", 0.5)
    )
    raw = rank.runs.candidates(p, rgb, g, z, context["neighbours"], context.get("seams") or ())
    separate = result.get("separateCovers", [])
    draft = select(
        p, rgb, g, rank.classify(p, raw, g, weights), threshold, result.get("wallReview"), separate
    )
    if not draft:
        return result
    out = dict(result, footprintReview=draft)
    keep = [
        q for q in separate if Polygon(q["part"]).intersection(Polygon(draft["part"])).area < 1e-6
    ]
    if keep:
        out["separateCovers"] = keep
    else:
        out.pop("separateCovers", None)
    return out
