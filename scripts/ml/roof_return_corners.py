"""Look for a missing inward turn at a convex eave corner, in native RGB.

Lengths are in metres until a proposal is projected back to the original pixels.
"""

import hashlib
import io
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point, Polygon

from .roof_eave_strips import polygon
from .roof_shadow_eaves import detect, eligible
from .roof_valley_release import probability
from .small_roof_elbows import _axes

PITCH = 0.15
PAD = 6
LIMIT = 47


@dataclass(frozen=True)
class Corner:
    point: np.ndarray
    basis: np.ndarray
    lengths: np.ndarray

    def xy(self, uv):
        return self.point + np.asarray(uv) @ self.basis

    def box(self, span, margin=0.0):
        x, y = np.asarray(span) - margin
        return Polygon(self.xy([[-0.10, -0.10], [x, -0.10], [x, y], [-0.10, y]]))


def corners(roof, g):
    pts = np.asarray(roof.exterior.coords[:-1], float)
    if not 4 <= len(pts) <= 80:
        return []
    axes, _ = _axes(pts)
    out = []
    for i, p in enumerate(pts):
        vec = pts[[(i + 1) % len(pts), i - 1]] - p
        lengths = np.linalg.norm(vec, axis=1)
        if min(lengths) * g < 1.65:
            continue
        u, v = vec / lengths[:, None]
        if (u[0] * v[1] - u[1] * v[0]) * (1 if roof.exterior.is_ccw else -1) < 0.93:
            continue
        # Retain a mildly skewed pair of sides to avoid creating slivers.
        # For a rounded corner use the roof's common axes if both agree.
        if abs(u @ v) > 0.14:
            dot = vec @ axes
            main = abs(dot).argmax(axis=1)
            basis = axes[:, main].T * np.sign(dot[np.arange(2), main])[:, None]
            if main[0] == main[1]:
                continue
        else:
            basis = np.array([u, v])
        out.append(Corner(p, basis / g, lengths * g))
    return out


def profile(rgb):
    """Prefix means along each arm, scanned at every possible displacement."""
    # First axis is the distance of the line from the existing edge.
    lo = PAD
    hi = PAD + LIMIT

    def stripe(i):
        return rgb[:, lo + i : hi + i, lo:hi, :]

    def avg(v):
        return np.cumsum(v, axis=2) / np.arange(1, LIMIT + 1, dtype=np.float32)

    before = (stripe(-2) + stripe(-1)) * 0.5
    after = (stripe(0) + stripe(1)) * 0.5
    diff = after - before
    a, b = before.mean(-1), after.mean(-1)
    power = abs(diff).mean(-1)
    support = avg(np.minimum(power, 60))
    jump = avg(power > 20)
    signed = abs(avg(b - a))
    body = avg(a)
    inside = avg(b)
    texture = avg(abs(b - stripe(3).mean(-1)))
    chroma = avg(np.ptp(diff, axis=-1))
    field = support + 10 * jump + signed * 0.3
    old = field[:, :1]
    echo = field.max(1, keepdims=True)
    signed_drop = avg(b - a)
    return field, [
        field,
        field - old,
        field - echo,
        support,
        jump,
        signed,
        signed_drop,
        body,
        inside,
        texture,
        chroma,
    ]


def options(image, roof, g):
    if (
        not (0.04 <= g <= 0.25 and 38 <= roof.area * g * g <= 900)
        or roof.geom_type != "Polygon"
        or not roof.is_valid
    ):
        return None
    frames = corners(roof, g)
    if not frames:
        return None
    coords = (np.arange(-PAD, LIMIT + PAD) + 0.5) * PITCH
    grid = np.stack(np.meshgrid(coords, coords, indexing="ij"), axis=-1)
    points = np.stack([f.xy(grid) for f in frames])
    raw = (
        cv2.remap(
            np.asarray(image),
            points.astype("f4").reshape(-1, len(coords), 2),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        .astype("f4")
        .reshape(*points.shape[:-1], 3)
    )
    pos = np.arange(LIMIT)
    x, y = pos[:, None] * PITCH, pos[None, :] * PITCH
    lens = np.stack([f.lengths for f in frames])
    allowed = (
        (x >= 0.85)
        & (y >= 0.85)
        & (x * y >= 2.75)
        & (x * y <= min(39, roof.area * g * g * 0.25))
        & (np.minimum(x, y) <= 4.3)
    )
    allowed = (
        allowed[None] & (x < lens[:, 0, None, None] - 0.52) & (y < lens[:, 1, None, None] - 0.52)
    )
    if not allowed.any():
        return None
    u, uu = profile(raw)
    v, vv = profile(raw.transpose(0, 2, 1, 3))

    def align(a):
        return np.roll(a, 1, 2)

    a = align(u)
    b = align(v).transpose(0, 2, 1)
    # A high gradient on one arm cannot compensate for a missing other arm.
    s = np.minimum(a, b) * 0.7 + (a + b) * 0.15
    s = np.where(allowed, s, -1).astype("f4")
    peak = (
        cv2.dilate(s.transpose(1, 2, 0).copy(), np.ones((5, 5), np.uint8))
        .reshape(LIMIT, LIMIT, len(frames))
        .transpose(2, 0, 1)
    )
    maxima = np.where((s >= peak) & (s >= 11), s, -1)
    take = np.argsort(-maxima.reshape(len(frames), -1), axis=1, kind="stable")[:, :9]
    k = np.repeat(np.arange(len(frames)), take.shape[1])
    i, j = np.unravel_index(take.ravel(), (LIMIT, LIMIT))
    good = maxima[k, i, j] > 0
    k, i, j = k[good], i[good], j[good]
    if len(k) == 0:
        return None
    cols = [np.minimum(i, j), np.maximum(i, j), i * j, s[k, i, j], s[k, i, j] - s.max((1, 2))[k]]
    for first, second in zip(uu, vv, strict=True):
        a1, b1 = first[k, i, j - 1], second[k, j, i - 1]
        cols.extend([np.minimum(a1, b1), np.maximum(a1, b1)])

    # At a genuine return the displaced lines stop at the inside corner.
    def ends(f, m, n, distance):
        q = np.minimum(n + distance, LIMIT - 1)
        return (f[k, m, q] * (q + 1) - f[k, m, n - 1] * n) / (q + 1 - n)

    for d in (2, 5):
        p, t = ends(u, i, j, d), ends(v, j, i, d)
        cols.extend([np.minimum(p, t), np.maximum(p, t), p + t - a[k, i, j] - b[k, i, j]])
    # Is the patch continuous with the exterior or with the main roof?
    lum = raw.mean(-1)

    def means(block):
        return block.mean(axis=(1, 2))

    def sq(dx, dy):
        offsets = np.array([0.12, 0.36, 0.64, 0.88])
        ix = (
            np.floor(offsets * i[:, None]).astype(int)
            if dx == 0
            else (i[:, None] if dx > 0 else np.zeros_like(i[:, None])) + np.arange(1, 5) * dx
        )
        iy = (
            np.floor(offsets * j[:, None]).astype(int)
            if dy == 0
            else (j[:, None] if dy > 0 else np.zeros_like(j[:, None])) + np.arange(1, 5) * dy
        )
        return lum[k[:, None, None], PAD + ix[:, :, None], PAD + iy[:, None, :]]

    band = sq(0, 0)
    corner = means(band)
    cols.extend([corner, band.std((1, 2)), band.min((1, 2)), band.max((1, 2))])
    for offset in (-1, 1):
        left, right = means(sq(offset, 0)), means(sq(0, offset))
        cols.extend(
            [
                np.minimum(left, right),
                np.maximum(left, right),
                abs(left - right),
                abs(left - corner) + abs(right - corner),
            ]
        )
    return frames, k, np.column_stack([i, j]) * PITCH, np.column_stack(cols).astype("f4")


VERSION = "eave-returns-v1"
MODEL = Path(__file__).with_name("data") / "fold-model" / VERSION


@cache
def weights():
    raw = MODEL.with_suffix(".npz").read_bytes()
    card = json.loads(MODEL.with_suffix(".json").read_text())
    if (
        card["version"] != VERSION
        or card.get("reviewOnly") is not True
        or hashlib.sha256(raw).hexdigest() != card["weights"]
    ):
        raise ValueError("Wrong corner model")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        return tuple(
            {k[len(key) + 1 :]: data[k] for k in data if k.startswith(key + "_")}
            for key in ("all", "intact")
        )


def detector_support(seed, guide, corner, patch, g):
    """Require the prior trace to exclude this corner and match the same roof."""
    if guide is None or not guide.is_valid or guide.is_empty or guide.geom_type != "Polygon":
        return False
    shared = seed.intersection(guide).area
    if shared < 0.8 * (seed.area + guide.area - shared) or guide.area - shared > 0.05 * seed.area:
        return False
    return bool(
        guide.distance(Point(corner.point)) * g >= 2.0
        and patch.intersection(guide).area <= 0.02 * patch.area
    )


def patch_at(seed, corner, span, g):
    # Leave 30 cm of fascia/registration allowance on both new edges.
    cut = corner.box(span, 0.30)
    patch = seed.intersection(cut)
    if (
        patch.geom_type != "Polygon"
        or patch.area * g * g < 2.0
        or patch.area * g * g < 0.90 * np.prod(span - 0.30)
    ):
        return None
    rest = seed.difference(cut)
    if (
        rest.geom_type != "Polygon"
        or not rest.is_valid
        or len(rest.interiors) != len(seed.interiors)
        or rest.area < seed.area * 0.82
        or len(rest.exterior.coords) != len(seed.exterior.coords) + 2
    ):
        return None
    return rest, patch


def detector_stop(guide, corner, span):
    """A detected elbow can cap a run before the next, brighter parallel eave."""
    pts = (np.asarray(guide.exterior.coords[:-1]) - corner.point) @ np.linalg.inv(corner.basis)
    choices = []
    for i, p in enumerate(pts):
        if min(p) < 0.65 or max(abs(p - span)) > 1.25:
            continue
        a, b = pts[[(i + 1) % len(pts), i - 1]] - p
        if a[0] > b[0]:
            a, b = b, a
        if a[0] < -0.75 and b[1] < -0.75 and abs(a[1]) < -0.3 * a[0] and abs(b[0]) < -0.3 * b[1]:
            choices.append(p)
    return min(choices, key=lambda p: np.linalg.norm(p - span), default=None)


def trace_arms(roof, guide, corner, spans, x, initial, g):
    """Only after a corner passes, test longer runs from the same two eaves."""
    best = None
    for span, features in zip(spans, x, strict=True):
        if np.any(span < initial - 0.42) or features[5] < 19:
            continue
        patch = roof.intersection(corner.box(span, 0.30))
        if not patch.area or patch.intersection(guide).area > 0.15 * patch.area:
            continue
        # Prefer the crossing where both arms have support, even when the
        # short end coincides with a high-contrast object inside the recess.
        value = np.sqrt(np.prod(span)) * min(features[5], 85)
        if best is None or value > best[0]:
            best = (value, span)
    if best is None:
        return None
    span = best[1]
    stop = detector_stop(guide, corner, span)
    if stop is not None:
        span = np.minimum(span, stop)
    # Retain an extra pixel of the original eave on ambiguous longer runs.
    allowance = 0.45 if max(span) > 4 else 0.30
    safe = span - (allowance - 0.30)
    parts = patch_at(roof, corner, safe, g)
    if not parts:
        return None
    return *parts, safe


def inspect(image, roof, g, guide=None):
    obs = options(image, roof, g)
    if obs is None:
        return dict(reason="no corner", candidates=0, proposal=None)
    frames, indices, spans, x = obs
    broad, detail = [probability(x, w) for w in weights()]
    scores = broad * detail
    # Without corroboration, consider only the first choice.
    best = int(scores.argmax())
    result = dict(reason="weak", candidates=len(x), proposal=None)
    for j in np.argsort(-scores, kind="stable"):
        if broad[j] < 0.70 or detail[j] < 0.80 or x[j, 3] < 20:
            continue
        corner = frames[indices[j]]
        pieces = patch_at(roof, corner, spans[j], g)
        if pieces is None:
            continue
        revised, patch = pieces
        picked = spans[j]
        if guide is not None:
            if not detector_support(roof, guide, corner, patch, g):
                result["reason"] = "unsupported"
                continue
            nearby = indices == indices[j]
            joint = trace_arms(roof, guide, corner, spans[nearby], x[nearby], spans[j], g)
            if joint is None:
                continue
            revised, patch, picked = joint
            reason = "earlier contour"
        else:
            if j != best or min(broad[j], detail[j]) < 0.86:
                continue
            reason = "two photo checks"
        return dict(
            reason=reason,
            candidates=len(x),
            scores=[float(broad[j]), float(detail[j])],
            proposal=dict(
                upper=polygon(revised),
                lower=polygon(patch),
                start=corner.point.tolist(),
                turn=corner.xy(picked - 0.30).tolist(),
                reviewOnly=True,
            ),
        )
    return result


def review(graph, photo, roof, g, guide=None):
    """Emit a proposed boundary for an unreviewed roof before generating folds."""
    if (
        guide is None
        or not eligible(graph, roof, g)
        or graph.get("lines")
        or graph.get("roofFaces")
        or detect(photo, roof, g) is not None
    ):
        return None
    return inspect(photo, roof, g, guide)["proposal"]
