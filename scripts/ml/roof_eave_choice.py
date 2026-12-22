"""Evaluate a complete eave at the last decision before a review split.

No image ID, address, height or target is used in the selector.
"""

import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from . import roof_eave_strips as strips
from . import roof_strip_junctions as junctions


def evidence(rgb, side, x, g):
    """Compare both corners, the proposed eave and its parallel neighbours."""
    frame = side.frame
    depths = side.depths
    # Cross-sections stop short of the outside corners. Use the top, middle
    # and bottom of the projected strip, so a tree hiding one end cannot
    # alone veto a good return.
    y = (np.arange(32) + 0.5) / 32 * frame.width
    dx = np.arange(-8, 9) * 0.125
    sections = depths[:, None] + dx

    def profile(rows):
        xy = np.stack(np.broadcast_arrays(rows[..., None], y), axis=-1)
        return junctions.sample(rgb, frame, g, xy)

    band = profile(sections)
    intensity = band.mean(-1)
    across = intensity[:, 2:] - intensity[:, :-2]
    peak = np.abs(across)
    here = peak[:, 5:10].max(1)
    elsewhere = np.maximum(peak[:, :5].max(1), peak[:, 10:].max(1))
    drop = intensity[:, 10:14].mean(1) - intensity[:, 3:7].mean(1)
    ends = drop.reshape(len(depths), 4, 8).mean(2)
    # Relative colour and within-band texture separate a change of material
    # from an illumination boundary within one plane.
    flags = [
        here.mean(1),
        np.median(here, 1),
        (here >= elsewhere).mean(1),
        (here - elsewhere).mean(1),
        (here > 18).mean(1),
        (drop > 20).mean(1),
        np.min(ends, 1),
        np.max(ends, 1),
        np.sort(ends, 1)[:, 1],
        np.ptp(ends, 1),
    ]
    surface = profile(
        np.array([-0.50, -0.25, 0, 0.25, 0.5, frame.length - 0.38, frame.length + 0.38])
    )
    out = surface.mean(-1)
    flags.extend(
        [
            np.abs(out[3] - out[1]).mean(),
            np.abs(out[6] - out[5]).mean(),
            (out[3] > out[1] + 12).mean(),
            np.abs(out[4] - out[0]).mean(),
        ]
    )
    pieces = []
    for region in (band[:, 1:7], band[:, 10:16]):
        v = region.mean(-1)
        chroma = region.mean(1)
        normalized = chroma / (chroma.sum(-1, keepdims=True) + 10)
        pieces.append(normalized)
        flags.extend(
            [
                np.std(v, axis=1).mean(1),
                np.std(v, axis=2).mean(1),
                np.median(np.abs(np.diff(v, axis=2)), axis=(1, 2)),
                (v < 55).mean((1, 2)),
                (v > 98).mean((1, 2)),
                np.median(v, axis=(1, 2)),
            ]
        )
    flags.extend(
        [np.abs(pieces[1] - pieces[0]).mean((1, 2)), np.abs(pieces[1] - pieces[0]).max(2).mean(1)]
    )
    # Competing hypotheses on the same side. Compare with the strongest
    # edge outside a quarter-metre tolerance, plus evidence on both returns.
    rival = abs(depths[:, None] - depths[None, :]) > 0.25
    for v in (here.mean(1), x[:, 25], x[:, 85], x[:, 122], x[:, 124]):
        flags.append(v - np.max(np.where(rival, v[None, :], 0), 1))
    return np.column_stack(np.broadcast_arrays(*flags)).astype("f4")


def inspect(photo, roof, g):
    sides, x = junctions.candidates(photo, roof, g)
    if not sides:
        return None
    img = np.asarray(photo)
    index = 0
    extra = []
    for side in sides:
        end = index + len(side.depths)
        extra.append(evidence(img, side, x[index:end], g))
        index = end
    return sides, x, np.column_stack([x, np.vstack(extra)])


def locate(sides, index):
    for side in sides:
        if index < len(side.depths):
            return side, float(side.depths[index]) - 0.25
        index -= len(side.depths)
    raise ValueError("Invalid rank")


def proposal(roof, g, sides, index):
    side, d = locate(sides, index)
    depth = junctions.corner_stop(roof, g, side.frame, d)
    p = strips.partition(roof, side, depth, g)
    if p:
        p["depthM"] = depth
    return p


VERSION = "eave-choice-v1"
MODEL = Path(__file__).parent / "data" / "fold-model" / VERSION


@cache
def weights():
    card = json.loads(MODEL.with_suffix(".json").read_text())
    file = MODEL.with_suffix(".npz")
    if (
        card["version"] != VERSION
        or card.get("reviewOnly") is not True
        or hashlib.sha256(file.read_bytes()).hexdigest() != card["weights"]
    ):
        raise ValueError("Different eave decision model")
    with np.load(file, allow_pickle=False) as data:
        return dict(data)


def approval(x, rank, check, p, g, prior):
    """Offer one rank winner only. Protect small roofs and thin shadow bands."""
    upper, lower = [Polygon(poly["ring"], poly["holes"]) for poly in (p["upper"], p["lower"])]
    span = upper.intersection(lower).length * g
    if upper.area * g * g <= 50 or span < 2 or lower.area * g * g < span:
        return None
    if prior and min(rank, check) >= 0.55:
        other = Polygon(prior["lower"]["ring"], prior["lower"]["holes"])
        if other.intersection(lower).area >= 0.80 * other.union(lower).area:
            return "same lower section"
    outer, inner, light, coverage, reverse, fill, contrast, ends = x[
        [13, 14, 21, 25, 27, 63, 86, 124]
    ]
    if fill < 0.62 or outer > 95 or inner < 78:
        return None
    depth = p["depthM"]
    if depth > span and min(rank, check) > 0.9 and ends > 0 and coverage > 0.80:
        return "continuous wing"
    if depth > span * 1.3 or (ends < 0 and outer > 88):
        return None
    if ends > 25 and coverage > 0.9 and contrast > 10 and light >= 88 and min(rank, check) > 0.50:
        return "both corners"
    if depth < 2 and (light < 86 or coverage < 0.7 or reverse > 0.20):
        return None
    if reverse >= 0.35 or coverage < 0.3:
        return None
    # A central seam or shaded plane can fool both models. Check for an
    # existing return, or a sustained edge with a lit surface behind it.
    if min(rank, check) >= 0.95 and ends > 0 and x[80] >= 0.30:
        return "anchored return"
    if (
        check >= 0.90
        and rank >= 0.20
        and (rank >= 0.5 or reverse <= 0.15)
        and light >= 85
        and ends > 0
        and contrast > 0
        and x[5] >= 0.5
    ):
        return "material change"
    return None


def compare(photo, roof, g, prior):
    """Return the previous decision and the protected alternative in one pass."""
    obs = inspect(photo, roof, g)
    if not obs:
        empty = dict(reason="no edge", proposal=None, candidates=0)
        return empty, empty
    sides, x, inputs = obs
    card, w = junctions.model()
    scores = junctions.probability(x, w)
    before = junctions.choose(roof, g, sides, x, scores, card["cutoff"], prior)
    if before["proposal"]:
        return before, before
    j = int(scores.argmax())
    p = proposal(roof, g, sides, j)
    if p:
        second = float(junctions.probability(inputs[j : j + 1], weights())[0])
        why = approval(x[j], float(scores[j]), second, p, g, prior)
        if why:
            return before, dict(proposal=p, reason=why, candidates=len(x), score=second)
    return before, before


def review(graph, photo, roof, g, *, detector_outline=None):
    """Use a pre-review detector outline in the same photo frame only after a skip."""
    if not strips.eligible(graph, roof, g):
        return None
    prior = strips.scan(photo, roof, g)["proposal"]
    choice = compare(photo, roof, g, prior)[1]["proposal"]
    if choice or detector_outline is None:
        return choice
    from . import roof_return_corners

    return roof_return_corners.review(graph, photo, roof, g, detector_outline)
