"""Verify adjoining runs of eave against the native photograph before restoring a step."""

import hashlib
import io
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from .roof_eave_strips import polygon
from .roof_shadow_eaves import detect, eligible
from .roof_valley_release import probability
from .small_roof_elbows import small_corners
from .stepped_roof import sample

VERSION = "eave-steps-v1"
MODEL = Path(__file__).with_name("data") / "fold-model" / VERSION


@dataclass(frozen=True)
class Step:
    # u points along the eave from the projecting side towards the recess.
    # v points into the roof. The short link is centred on centre.
    centre: np.ndarray
    u: np.ndarray
    v: np.ndarray
    depth: float


def features(photo, g, steps):
    """Compare both eaves and their connector with the two straight alternatives."""
    rgb = np.asarray(photo.convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("f4")
    origin = np.array([s.centre for s in steps])
    u = np.array([s.u for s in steps])
    v = np.array([s.v for s in steps])
    h = np.array([s.depth / 2 for s in steps])
    start = origin - v * h[:, None] / g
    finish = origin + v * h[:, None] / g
    # Five pieces: outer run, inner run, crossarm and both false extensions.
    run = np.linspace(0.17, 1.75, 10)[None, :, None]
    left, right = -u[:, None] * run / g, u[:, None] * run / g
    link = np.linspace(-0.82, 0.82, 10)[None, :, None] * h[:, None, None] * v[:, None] / g
    pieces = np.stack(
        [
            start[:, None] + left,
            finish[:, None] + right,
            origin[:, None] + link,
            start[:, None] + right,
            finish[:, None] + left,
        ],
        axis=1,
    )
    normal = np.stack([v, v, -u, v, v], axis=1)
    offsets = np.array([-0.65, -0.36, -0.18, 0.18, 0.36, 0.65])
    xy = (
        pieces[:, :, :, None, :]
        + normal[:, :, None, None, :] * offsets[None, None, None, :, None] / g
    )
    pix = sample(lab, xy)
    cols = []

    def ratios(x):
        a, b, arm, c, d = x.T
        cols.extend(
            [a, b, arm, c, d, np.minimum(a, b), np.maximum(a, b), a - d, b - c, a + b - c - d]
        )

    for i, j in ((2, 3), (1, 4), (0, 5)):
        delta = pix[:, :, :, j] - pix[:, :, :, i]
        strength = np.linalg.norm(delta, axis=3)
        ratios(np.minimum(100, strength).mean(axis=2))
        ratios(delta[:, :, :, 0].mean(axis=2))
        ratios(np.linalg.norm(delta.mean(axis=2), axis=2))
        ratios((strength > 20).mean(axis=2))
        ratios(np.linalg.norm(delta[:, :, :, 1:], axis=3).mean(axis=2))
    # The surface above the recessed edge and on the projecting side should
    # remain roof-coloured. Compare those regions with both sides of the gap.
    regions = pix.mean(axis=2)
    for k in (1, 4):
        for a, b in ((0, 1), (0, 2), (1, 2), (0, 3), (1, 4)):
            cols.append(np.linalg.norm(regions[:, a, k] - regions[:, b, k], axis=1))
    return np.column_stack(cols).astype("f4")


@cache
def weights():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    data = MODEL.with_suffix(".npz").read_bytes()
    if (
        not card.get("reviewOnly")
        or card["version"] != VERSION
        or hashlib.sha256(data).hexdigest() != card["weights"]
    ):
        raise ValueError("Changed step classifier")
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        return dict(archive)


@dataclass(frozen=True)
class Side:
    index: int
    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    width: float
    g: float

    def xy(self, x, y):
        return self.origin + (self.u * x + self.v * y) / self.g


@dataclass(frozen=True)
class Run:
    low: float
    high: float
    depth: float


def sides(roof, g):
    pts = np.asarray(roof.exterior.coords[:-1])
    for i, vec in enumerate(np.roll(pts, -1, axis=0) - pts):
        length = np.linalg.norm(vec)
        if not 6 <= length * g <= 39:
            continue
        u = vec / length
        v = u[::-1] * [-1, 1] * (1 if roof.exterior.is_ccw else -1)
        yield Side(i, pts[i], u, v, length * g, g)


def runs(side, guide):
    xy = (np.asarray(guide.exterior.coords) - side.origin) @ np.stack([side.u, side.v]).T * side.g
    # A projecting roof can contain unrelated, equally parallel edges. Require
    # the detector to traverse the same face in the same direction.
    if not guide.exterior.is_ccw:
        xy = xy[::-1]
    if np.linalg.det(np.stack([side.u, side.v])) < 0:
        xy = xy[::-1]
    out = []
    for (x, y), (a, b) in zip(xy[:-1], xy[1:], strict=True):
        if a - x < 1.65 or abs(y - b) > 0.32 * (a - x) or max(abs(y), abs(b)) > 3.15:
            continue
        lo = max(0.0, x)
        hi = min(side.width, a)
        if hi - lo < 1.6:
            continue
        out.append(Run(lo, hi, (y + b) / 2))
    out.sort(key=lambda r: r.low)
    merged = []
    for r in out:
        if merged and abs(merged[-1].depth - r.depth) < 0.28 and abs(merged[-1].high - r.low) < 0.7:
            prev = merged.pop()
            r = Run(prev.low, r.high, (prev.depth + r.depth) / 2)
        merged.append(r)
    return merged


def transitions(side, runs):
    for i, (a, b) in enumerate(zip(runs[:-1], runs[1:], strict=True)):
        gap = b.low - a.high
        h = b.depth - a.depth
        if 0.6 <= abs(h) <= 3.35 and -0.55 <= gap <= min(2.3, 1.75 * abs(h)):
            yield (
                i,
                Step(
                    side.xy((a.high + b.low) / 2, (a.depth + b.depth) / 2),
                    side.u * np.sign(h),
                    side.v,
                    abs(h),
                ),
            )


def classify(im, g, steps, w=None):
    return probability(features(im, g, steps), weights() if w is None else w)


@dataclass(frozen=True)
class Fit:
    edge: int
    points: np.ndarray
    scores: tuple
    inferred: bool


def complete_runs(side, guide, raw):
    """A projection sometimes trails off into a taper. Look for an observed
    return point on the other side instead of copying the diagonal."""
    if len(raw) != 2:
        return raw, None
    xy = (
        (np.asarray(guide.exterior.coords[:-1]) - side.origin)
        @ np.stack([side.u, side.v]).T
        * side.g
    )
    for rev in (False, True):
        left, right = raw
        q = xy.copy()
        if rev:
            left, right = [Run(side.width - r.high, side.width - r.low, r.depth) for r in raw[::-1]]
            q[:, 0] = side.width - q[:, 0]
        if right.depth > -0.5 or left.depth < 0 or left.low > 1.2 or side.width - right.high < 3.5:
            continue
        shoulder = [
            (x, y)
            for x, y in q
            if x > right.high + 1.5 and x >= side.width - 1.8 and 0.5 <= y <= 2.4
        ]
        if not shoulder:
            continue
        x, y = min(shoulder, key=lambda p: p[1])
        if y - right.depth > 3.35 or x - right.high > 4.5:
            continue
        # The unknown end lies between the last observed high edge and
        # a point on the falling arm. Recheck it against RGB below.
        end = Run(right.high + min(1.55, (x - right.high) / 2), side.width, y)
        # If the original trace contains a short straight arm beyond a
        # rounded shoulder, keep the far end as a bound on the ledge.
        cap = max((yy for xx, yy in shoulder if abs(x - xx) < 0.24 and yy - y < 1.0), default=y)
        if rev:
            return [Run(0, side.width - end.low, y), *raw], (0, cap)
        return [*raw, end], (2, cap)
    return raw, None


def fit_side(photo, side, raw, inferred, *, detector_guided=False):
    if len(raw) < 2 or len(raw) > 6:
        return None
    if raw[0].low > 1.25 or side.width - raw[-1].high > 1.25:
        return None
    # Consecutive runs must explain the entire side. Rejoin noisy pieces
    # on the same line rather than introducing a tiny tooth.
    layers = []
    for r in raw:
        if layers and abs(layers[-1].depth - r.depth) < 0.42 and abs(r.low - layers[-1].high) < 0.8:
            old = layers.pop()
            r = Run(
                old.low,
                r.high,
                ((old.high - old.low) * old.depth + (r.high - r.low) * r.depth)
                / (old.high - old.low + r.high - r.low),
            )
        layers.append(r)
    raw = layers
    pairs = list(transitions(side, raw))
    if not pairs or len(pairs) != len(raw) - 1:
        return None
    if sum(r.high - r.low for r in raw) < side.width * 0.72:
        return None
    if any(r.high - r.low < 1.75 for r in raw):
        return None
    # Probe a narrow window about each observed transition. Both sides of a
    # deep recess can look stronger at the existing eave than at a noisy trace.
    steps = []
    for j, s in pairs:
        a, b = raw[j : j + 2]
        depths = [a.depth, b.depth]
        if abs(a.depth - b.depth) > 2.2:
            depths[int(b.depth < a.depth)] = 0.0
        for shift in [0.0, -0.15, 0.15, -0.30, 0.30, -0.45, 0.45]:
            x = (a.high + b.low) / 2 + shift
            steps.append(Step(side.xy(x, sum(depths) * 0.5), s.u, s.v, abs(depths[1] - depths[0])))
    scores = classify(photo, side.g, steps).reshape(len(pairs), -1)
    probs = scores.max(1)
    if len(pairs) == 1:
        # A single high-contrast seam is often a shadow. It needs a full,
        # near-straight return to the old outline and a short observed shoulder.
        a, b = raw
        if (
            abs(b.low - a.high) > 1.15
            or max(a.depth, b.depth) < 0.8
            or min(abs(a.depth), abs(b.depth)) > 0.20
        ):
            return None
        if scores[0, 0] < 0.60 or max(a.low, side.width - b.high) > 0.55:
            return None
    elif min(probs) < 0.70 or np.mean(probs) < 0.85 or min(scores[:, 0]) < 0.30:
        return None
    offsets = []
    for i, r in enumerate(raw):
        d = r.depth
        if inferred and i == inferred[0]:
            d = inferred[1]
        if d > 0.3:
            # Retain a registration margin on the side facing the roof.
            d = max(0.0, d - (max(0.12, side.g) if d > 2.2 else 0.32))
        elif (
            d < -0.28
            and len(pairs) > 1
            and min(t.depth for t in raw) > -1.15
            and max(t.depth for t in raw) < 2
        ):
            d = min(0.0, d + 0.10)
        else:
            d = 0.0
        offsets.append(d)
    offsets = np.asarray(offsets)
    if (np.abs(np.diff(offsets)) < 0.45).any():
        return None
    points = [side.xy(0, offsets[0])]
    for j, _ in pairs:
        a, b = raw[j : j + 2]
        x = (a.high + b.low) / 2
        # Preserve the projecting shoulder on a blurred step.
        if max(a.depth, b.depth) >= 2:
            # Deep tapered recesses keep the full shoulder on each side.
            x = b.low - 0.30 if b.depth > a.depth else a.high + 0.30
        else:
            x += np.sign(b.depth - a.depth) * min(0.38, abs(b.low - a.high) * 0.40)
        points.extend([side.xy(x, offsets[j]), side.xy(x, offsets[j + 1])])
    points.append(side.xy(side.width, offsets[-1]))
    if len(pairs) == 1 and probs[0] < 0.80:
        # The search above moves along the eave at the original depth.
        # The registration allowance moves the drawn inset across it. Test
        # the exact final segment once, with the same score requirement.
        if not detector_guided:
            return None
        actual = Step(
            (points[1] + points[2]) * 0.5,
            pairs[0][1].u,
            side.v,
            abs(offsets[1] - offsets[0]),
        )
        probs = classify(photo, side.g, [actual])
        if probs[0] < 0.80:
            return None
    return Fit(side.index, np.asarray(points), tuple(map(float, probs)), bool(inferred))


def apply(roof, g, fit):
    from shapely.geometry import Polygon

    points = np.roll(np.array(roof.exterior.coords[:-1]), -fit.edge, axis=0)
    # Move only the two affected end points and stay on their adjoining eaves.
    path = fit.points.copy()
    u = points[1] - points[0]
    for idx, p, prev in ((0, points[0], points[-1]), (-1, points[1], points[2])):
        if np.linalg.norm(path[idx] - p) < 1e-5:
            continue
        v = prev - p
        if abs(v @ u) > 0.2 * np.linalg.norm(u) * np.linalg.norm(v):
            return None
        a, _ = np.linalg.solve(np.stack([v, u], axis=1), path[idx] - p)
        if a > 0.6:
            return None
        path[idx] = p + a * v
    proposed = Polygon([*path, *points[2:]], roof.interiors)
    if not proposed.is_valid or proposed.symmetric_difference(roof).area > 0.12 * roof.area:
        return None
    return proposed


def propose(photo, roof, g, guide):
    if not (0.04 <= g <= 0.25) or guide is None:
        return []
    if any(p.geom_type != "Polygon" or not p.is_valid or p.is_empty for p in (guide, roof)):
        return []
    shared = roof.intersection(guide).area
    if shared < 0.80 * (roof.area + guide.area - shared):
        return []
    found = []
    for side in sides(roof, g):
        trace, inferred = complete_runs(side, guide, runs(side, guide))
        fit = fit_side(photo, side, trace, inferred, detector_guided=True)
        if fit:
            result = apply(roof, g, fit)
            if result is not None:
                found.append((result, fit))
    return found


def review(graph, photo, roof, g, *, detector_outline=None):
    """Return a separate whole-perimeter draft. Never reinterpret a lower-level split."""
    from .roof_eave_choice import review as previous

    if (
        detector_outline is None
        or not eligible(graph, roof, g)
        or any(graph.get(key) for key in ("lines", "roofFaces", "apexes", "visibleSeams"))
        or detect(photo, roof, g) is not None
    ):
        return None
    prior = previous(graph, photo, roof, g, detector_outline=detector_outline)
    if prior:
        if "turn" not in prior or not prior["reviewOnly"]:
            return None
        from shapely.geometry import Polygon

        roof = Polygon(prior["upper"]["ring"], prior["upper"]["holes"])
    options = propose(photo, roof, g, detector_outline)
    if len(options) != 1:
        return None
    result, fit = options[0]
    # Do not trade a previously recovered turn for a new one.
    old = small_corners(roof, g)
    now = small_corners(result, g)
    if len(now) <= len(old) or (
        len(old)
        and np.any(np.min(np.linalg.norm(old[:, None] - now[None], axis=2), axis=1) * g > 0.55)
    ):
        return None
    xy = np.array(result.exterior.coords[:-1])
    if np.any(xy < 0) or np.any(xy >= np.array(photo.size)):
        return None
    return dict(
        version=VERSION,
        reviewOnly=True,
        prior=polygon(roof),
        outline=polygon(result),
        edge=fit.edge,
        returns=len(fit.scores),
        scores=list(fit.scores),
        inferredShoulder=fit.inferred,
        addedM2=float(result.difference(roof).area * g * g),
        removedM2=float(roof.difference(result).area * g * g),
    )
