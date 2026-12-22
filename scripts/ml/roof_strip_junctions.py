"""Rank eave cuts from perimeter returns, photographed corners and paired hip runs.

Inputs are RGB and a registered 2D footprint. All distances are in metres.
The previous release supplies the candidate sides and the clipping operation.
"""

import hashlib
import json
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from . import roof_eave_strips as strips
from .roof_valley_release import probability

VERSION = "strip-junctions-v1"
MODEL = Path(__file__).parent / "data" / "fold-model" / VERSION


def interval(rim, x):
    """First and last crossings plus total width, respecting inward steps."""
    a = rim
    b = np.roll(a, -1, axis=0)
    hit = (a[:, 0] > x[:, None]) != (b[:, 0] > x[:, None])
    dx = b[:, 0] - a[:, 0]
    y = a[:, 1] + (x[:, None] - a[:, 0]) * ((b[:, 1] - a[:, 1]) / np.where(abs(dx) > 1e-9, dx, 1))
    count = hit.sum(1)
    order = np.sort(np.where(hit, y, np.inf), axis=1)
    order = np.where(np.isfinite(order), order, 0)
    lo = order[:, 0]
    hi = order[np.arange(len(order)), np.maximum(0, count - 1)]
    width = order[:, 1::2].sum(1) - order[:, ::2].sum(1)
    return lo, hi, width, count


def sample(rgb, frame, g, q):
    uv = (frame.world(q) / g).astype("f4")
    maps = cv2.convertMaps(uv.reshape(-1, q.shape[-2], 2), None, cv2.CV_16SC2)
    return cv2.remap(rgb, *maps, cv2.INTER_LINEAR).astype("f4").reshape(*q.shape[:-1], 3)


def line_evidence(rgb, frame, g, a, b):
    """Score coherent crease contrast against parallel control lines."""
    delta = b - a
    normal = delta[:, ::-1] * [-1, 1] / np.maximum(0.01, np.linalg.norm(delta, axis=1)[:, None])
    centres = a[:, None] + np.linspace(0.08, 0.92, 23)[None, :, None] * delta[:, None]
    offsets = np.arange(-3, 4) * 0.20
    pts = centres[:, None] + normal[:, None, None] * offsets[None, :, None, None]
    rgb = sample(rgb, frame, g, pts)
    jump = (rgb[:, 2:] - rgb[:, :-2]).mean(-1)
    seam = (rgb[:, 1:-1] - 0.5 * (rgb[:, 2:] + rgb[:, :-2])).mean(-1)
    power = np.maximum(abs(jump), 1.5 * abs(seam))
    signal = np.minimum(power, 36).mean(2) * 0.6 + np.minimum(abs(jump.mean(2)), 36) * 0.4
    centre = signal[:, 1:4].max(1)
    return centre, centre - 0.5 * (signal[:, 0] + signal[:, 4]), (power[:, 2] > 13).mean(1)


def geometry(rgb, roof, g, side):
    f = side.frame
    d = side.depths
    rim = (np.array(roof.exterior.coords)[:-1] * g - f.origin) @ f.basis
    lo, hi, covered, count = interval(rim, d + 0.35)
    out_lo, out_hi, outer, nout = interval(rim, d - 0.35)
    deep_lo, deep_hi, deep, _ = interval(rim, np.minimum(d + 1.6, f.length - 0.01))
    span = np.maximum(0.1, hi - lo)
    width = f.width
    # A projected pair of returns defines the supporting eave. An identical
    # colour change across the middle of a continuous gable has no return.
    a, b = rim, np.roll(rim, -1, axis=0)
    xmid = 0.5 * (a[:, 0] + b[:, 0])
    run = abs(a[:, 1] - b[:, 1])
    parallel = (abs(a[:, 0] - b[:, 0]) < 0.12 * run) & (run > 0.50)
    near = abs(d[:, None] - xmid)
    nearest = np.min(np.where(parallel, near, f.length), 1)
    support = np.where(parallel & (near < 0.55), run, 0).sum(1)
    look = np.column_stack([lo, hi])
    close = np.abs(look[:, :, None] - a[:, 1])
    stop = np.hypot(d[:, None, None] - a[:, 0], close).min(2)
    sides = np.maximum(0, d[:, None] - a[:, 0])
    border = np.where(close < 0.40, sides[:, None, :], 0).max(2)
    # The size and continuity of the candidate upper roof and both side eaves.
    left = np.maximum(0.1, f.length - d)
    fill = roof.area * g * g / (width * f.length)
    flags = [
        np.full_like(d, fill),
        side.features[:, 12] - fill,
        side.features[:, 11] * d / np.maximum(0.1, side.features[:, 5]),
        left,
        span,
        span / width,
        (hi - lo) - covered,
        count,
        nout,
        outer / span,
        outer,
        deep / span,
        (out_lo - lo),
        (hi - out_hi),
        abs(deep_lo - lo) + abs(deep_hi - hi),
        np.minimum(span, left) / np.maximum(span, left),
        nearest,
        support / width,
        stop.min(1),
        stop.max(1),
        border.min(1),
        border.max(1),
    ]

    def xy(x, y):
        return np.column_stack(np.broadcast_arrays(x, y))

    def evidence(a, b):
        return line_evidence(rgb, f, g, a, b)

    # Look for one continuous fascia over the whole proposed upper edge.
    flags.extend(evidence(xy(d, lo), xy(d, hi)))
    flags.extend(evidence(xy(0, lo), xy(0, hi)))
    flags.extend(evidence(xy(f.length, lo), xy(f.length, hi)))
    middle = (hi + lo) / 2
    reach = np.minimum(4.0, np.minimum(span * 0.47, left * 0.67))
    inside = np.minimum(2.5, left * 0.75)
    outside = np.minimum(2.5, d + 0.5)

    def paired(first, second):
        for u, v in zip(first, second, strict=True):
            flags.extend((np.minimum(u, v), np.maximum(u, v)))

    corners = []
    for y, sign in [(lo, 1), (hi, -1)]:
        c = xy(d, y)
        eave = evidence(c, xy(d, y + sign * reach))
        inward = evidence(c, xy(d + inside, y))
        outward = evidence(c, xy(d - outside, y))
        hip = evidence(c, xy(d + reach, y + sign * reach))
        # Competing explanation if the original hip already passes through
        # the strip, with a control at the old corner along the same axis.
        old = evidence(xy(0, y), xy(reach, y + sign * reach))
        corners.append(
            [
                np.minimum(eave[0], inward[0]),
                inward[0] - outward[0],
                hip[0],
                hip[1],
                hip[2],
                old[0],
                hip[0] - old[0],
                np.minimum(eave[0], hip[0]),
            ]
        )
    paired(*corners)
    for centre in (f.length / 2, (f.length + d) / 2):
        flags.extend(evidence(xy(centre, lo), xy(centre, hi)))
    flags.extend(evidence(xy(d, middle), xy(d + inside, middle)))
    # A ridge or solar stripe has roof material on both sides. A lower
    # section may have its own rim and a different surface in shade.
    x = d[:, None, None] + np.array([-0.68, -0.36, 0.36, 0.68])[:, None]
    y = lo[:, None, None] + span[:, None, None] * np.linspace(0.08, 0.92, 25)
    bands = sample(rgb, f, g, np.stack(np.broadcast_arrays(x, y), axis=-1))
    dark, light = bands[:, :2].mean(1), bands[:, 2:].mean(1)
    chroma = dark / (dark.sum(2, keepdims=True) + 1) - light / (light.sum(2, keepdims=True) + 1)
    gain = (light - dark).mean(2)
    flags.extend(
        (
            np.mean(abs(chroma), axis=(1, 2)),
            np.median(gain, 1),
            np.mean(gain > 25, axis=1),
            np.median(dark.mean(2), 1),
            np.median(light.mean(2), 1),
            np.min(np.stack([gain[:, :6].mean(1), gain[:, -6:].mean(1)]), axis=0),
        )
    )
    return np.column_stack(flags).astype("f4")


def candidates(photo, roof, g):
    sides = strips.bank(photo, roof, g, align_mask=True)
    if not sides:
        return [], None
    rgb = np.asarray(photo.convert("RGB"))
    x = np.vstack([np.column_stack([s.features, geometry(rgb, roof, g, s)]) for s in sides])
    return sides, x


def corner_stop(roof, g, frame, depth):
    """Back off an overshoot when the two shoulders imply a single straight eave.

    A flank on one side alone cannot establish both corners. A real hip may be
    asymmetric. Never extend a cut beyond what the model saw in the photo.
    """
    rim = (np.array(roof.exterior.coords)[:-1] * g - frame.origin) @ frame.basis
    end = np.roll(rim, -1, axis=0)
    dx, dy = np.abs(end - rim).T
    parallel = (dy >= 0.45) & (dx <= 0.1 * dy)
    aligned = parallel & (np.maximum(abs(rim[:, 0] - depth), abs(end[:, 0] - depth)) <= 1.25)
    low = np.minimum(rim[:, 1], end[:, 1])
    high = np.maximum(rim[:, 1], end[:, 1])
    left = np.flatnonzero(aligned & (low < 0.4) & (high < frame.width - 0.4))
    right = np.flatnonzero(aligned & (high > frame.width - 0.4) & (low > 0.4))
    if len(left) != 1 or len(right) != 1 or (low[right[0]] - high[left[0]]) < 2:
        return depth
    xs = np.r_[rim[[left[0], right[0]], 0], end[[left[0], right[0]], 0]]
    if np.ptp(xs) > 0.32:
        return depth
    return min(depth, float(xs.min() - 0.125))


@cache
def model():
    card = json.loads(MODEL.with_suffix(".json").read_text())
    file = MODEL.with_suffix(".npz")
    if (
        card["version"] != VERSION
        or not card["reviewOnly"]
        or hashlib.sha256(file.read_bytes()).hexdigest() != card["weights"]
    ):
        raise ValueError("Different junction ranker")
    with np.load(file, allow_pickle=False) as data:
        return card, dict(data)


def supported_prior(prior, roof, g, sides, scores, cutoff):
    """For irregular plans keep an earlier split only if this model independently
    backs the same strip and neither eave shoulder lies in its path."""
    if not prior:
        return False
    old = Polygon(prior["lower"]["ring"], prior["lower"]["holes"])
    start = 0
    for s in sides:
        end = start + len(s.depths)
        near = abs(s.depths - 0.25 - prior["depthM"]) <= 0.25
        if np.any(near & (scores[start:end] >= cutoff)):
            limit = corner_stop(roof, g, s.frame, prior["depthM"])
            candidate = roof.intersection(s.section(limit, g))
            if candidate.symmetric_difference(old).area * g * g <= 1.0e-6:
                return True
        start = end
    return False


def veto(shade, score, depth, previous, lower):
    """Check a new suggestion independently of the learned ranking.

    The reference selector already checks broad bands. Agreement means
    the same *region*, not merely two cuts with similar depth.
    """
    if previous:
        old = Polygon(previous["lower"]["ring"], previous["lower"]["holes"])
        if old.intersection(lower).area >= 0.7 * old.union(lower).area:
            return None
    outer, inner, light, coverage, reversed_edge = shade[[13, 14, 21, 25, 27]]
    if depth < 2.0:
        # Thin shadows commonly follow a hip. Require a lit inboard edge
        # and nearly continuous support, including both corner regions.
        if coverage < 0.85 or light < 88 or shade[-1] < 10:
            return "narrow shadow"
    if reversed_edge > 0.18:
        return "broken eave"
    if outer < 88 and inner - outer >= 24:
        return None
    # A bright lower roof needs stronger evidence than a shadowed one.
    if score < 0.90 or coverage < 0.60:
        return "weak level change"
    return None


def choose(roof, g, sides, x, scores, cutoff, prior=None):
    best = int(scores.argmax())
    result = dict(candidates=len(x), score=float(scores[best]), proposal=None)
    if scores[best] < cutoff:
        return dict(result, reason="weak")
    # A single axis does not describe a complex floor plan. Require independent
    # agreement for those plans rather than trusting the largest shadow.
    if x[best, 63] <= 0.75:
        if supported_prior(prior, roof, g, sides, scores, cutoff):
            return dict(result, reason="corroborated", proposal=prior)
        return dict(result, reason="irregular plan")
    if x[best, 27] >= 0.33:
        return dict(result, reason="reversed contrast")
    features = x[best]
    for side in sides:
        if best >= len(side.depths):
            best -= len(side.depths)
            continue
        raw = float(side.depths[best]) - 0.25
        depth = corner_stop(roof, g, side.frame, raw)
        p = strips.partition(roof, side, depth, g)
        if not p:
            return dict(result, reason="invalid partition")
        upper, lower = [Polygon(q["ring"], q["holes"]) for q in (p["upper"], p["lower"])]
        span = upper.intersection(lower).length * g
        evidence = dict(**result, stepM=raw, depthM=depth)
        if upper.area * g * g <= 50:
            return dict(evidence, reason="small main roof")
        if depth >= span or lower.area * g * g <= 1.25 * span:
            return dict(evidence, reason="wing or narrow band")
        proposal = dict(**p, depthM=depth)
        if reason := veto(features, result["score"], depth, prior, lower):
            return dict(evidence, reason=reason, rejected=proposal)
        return dict(evidence, reason="review", proposal=proposal)
    raise AssertionError("No side for selected junction")


def scan(photo, roof, g, prior=None, *, fitted=None):
    sides, x = candidates(photo, roof, g)
    if not sides:
        return dict(reason="no edge", candidates=0, proposal=None)
    card, weights = fitted or model()
    scores = probability(x, weights)
    return choose(roof, g, sides, x, scores, card["cutoff"], prior)


def review(graph, photo, roof, g):
    """Offer a review-only partition after the existing shadow stage."""
    if not strips.eligible(graph, roof, g):
        return None
    return scan(photo, roof, g, strips.scan(photo, roof, g)["proposal"])["proposal"]
