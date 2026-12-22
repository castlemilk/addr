"""Decode valley lines directly from learned image fields in the registered aerial frame."""

import hashlib
import json
from functools import lru_cache
from itertools import product

import cv2
import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points

from .direct_valleys import REGISTRATION, inputs, roof_chip

VIEWS = list(product((False, True), repeat=3))


@lru_cache(maxsize=2)
def session(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def fields(chip, engine):
    # Average the eight square symmetries in the original coordinate frame.
    crops = []
    for transpose, fy, fx in VIEWS:
        v = chip.swapaxes(0, 1) if transpose else chip
        crops.append(v[:: -1 if fy else 1, :: -1 if fx else 1])
    out = engine.run(["valleys"], {"roof": inputs(crops)})[0]
    for k, (transpose, fy, fx) in enumerate(VIEWS):
        v = out[k, :, :: -1 if fy else 1, :: -1 if fx else 1].copy()
        if fx:
            v[4] *= -1
            v[6] *= -1
        if fy:
            v[4] *= -1
            v[7] *= -1
        if transpose:
            v = v.swapaxes(1, 2)
            v[3] *= -1
            v[[6, 7]] = v[[7, 6]]
        out[k] = v
    mean = out.mean(axis=0)
    mean[:3] = 1 / (1 + np.exp(-np.clip(mean[:3], -20, 20)))
    return mean


def sample(field, xy):
    """Bilinear interpolation at arbitrary head-cell coordinates."""
    shape = xy.shape[:-1]
    xy = np.clip(xy.reshape(-1, 2), 0, np.asarray(field.shape[::-1]) - 1.00001)
    x, y = xy.T
    i, j = x.astype(int), y.astype(int)
    dx, dy = x - i, y - j
    return (
        (1 - dy) * ((1 - dx) * field[j, i] + dx * field[j, i + 1])
        + dy * ((1 - dx) * field[j + 1, i] + dx * field[j + 1, i + 1])
    ).reshape(shape)


def fit_peak(m, x, y):
    patch = np.s_[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]
    yy, xx = np.mgrid[patch]
    p = m[(slice(None), *patch)]
    weight = np.maximum(0, p[1] - 0.22) ** 2 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 4)
    norm = weight.sum()
    if norm < 1e-5:
        return None
    w = weight / norm
    votes = np.array([((xx + 4 * p[6]) * w).sum(), ((yy + 4 * p[7]) * w).sum()])
    center = [x, y] + 0.75 * np.clip(votes - [x, y], -1.35, 1.35)
    co, si = (float((p[k] * w).sum()) for k in (3, 4))
    coherence = np.hypot(co, si)
    angle = np.arctan2(si, co) / 2
    half = 4 * np.exp(np.clip((p[5] * w).sum(), -1.4, 1.85))
    # Refine each end against the learned tip field, allowing unequal distances to the centre.
    angles = angle + np.deg2rad(np.array([-12, -6, 0, 6, 12]))
    direction = np.column_stack([np.cos(angles), np.sin(angles)])
    cross = np.column_stack([-direction[:, 1], direction[:, 0]])
    offsets = np.array([-0.65, 0, 0.65])
    centers = (center + cross[:, None, :] * offsets[None, :, None]).reshape(-1, 2)
    dirs = np.repeat(direction, len(offsets), axis=0)
    scales = half * np.array([0.64, 0.82, 1, 1.2, 1.42])
    probe = np.linspace(0.12, 1, 7)
    ends, strengths = [], []
    for sign in (-1, 1):
        pos = centers[:, None, :] + sign * dirs[:, None, :] * scales[None, :, None]
        samples = (
            centers[:, None, None, :]
            + (pos - centers[:, None, :])[:, :, None, :] * probe[None, None, :, None]
        )
        value = 0.60 * sample(m[1], samples).mean(axis=2) + 0.40 * sample(m[2], pos)
        value -= 0.06 * np.abs(np.log(scales / half))[None, :]
        idx = value.argmax(axis=1)
        ends.append(pos[np.arange(len(pos)), idx])
        strengths.append(value[np.arange(len(pos)), idx])
    both = (strengths[0] + strengths[1]) / 2
    choice = (
        both
        - np.repeat(0.025 * np.abs(angles - angle) / np.deg2rad(12), len(offsets))
        - 0.009 * np.tile(np.abs(offsets), len(angles))
    ).argmax()
    line = np.stack([ends[0][choice], ends[1][choice]])
    score = 0.49 * float(m[0, y, x]) + 0.44 * both[choice] + 0.07 * min(1, coherence)
    return 2 * line + 0.5, float(score)


def receivers(roof, gsd):
    """Locate inward eave corners on the registered footprint, with their roof-side bisectors."""
    # Coalescing subpixel survey vertices prevents a tiny sliver from defining the eave angle.
    geom = roof.simplify(0.12 / gsd, preserve_topology=True)
    result = []
    for part in [geom] if geom.geom_type == "Polygon" else getattr(geom, "geoms", []):
        if part.geom_type != "Polygon":
            continue
        for hole, ring in enumerate((part.exterior, *part.interiors)):
            p = np.array(ring.coords[:-1])
            prev, nxt = np.roll(p, 1, axis=0) - p, np.roll(p, -1, axis=0) - p
            lengths = np.minimum(np.linalg.norm(prev, axis=1), np.linalg.norm(nxt, axis=1))
            prev /= np.maximum(np.linalg.norm(prev, axis=1, keepdims=True), 1e-6)
            nxt /= np.maximum(np.linalg.norm(nxt, axis=1, keepdims=True), 1e-6)
            turn = (prev[:, 0] * nxt[:, 1] - prev[:, 1] * nxt[:, 0]) * (1 if ring.is_ccw else -1)
            if hole:
                turn *= -1
            for j in np.flatnonzero((lengths * gsd > 0.65) & (turn > 0.62)):
                v = -(prev[j] + nxt[j])
                result.append((p[j], v / np.linalg.norm(v)))
    return result


def bound_line(points, roof, gsd, corners=()):
    """Receive a nearby eave along the predicted direction. Retain distant interior ends."""
    if not roof.is_valid:
        roof = roof.buffer(0)
    p = points.copy()
    unit = p[1] - p[0]
    length = np.linalg.norm(unit)
    if length * gsd < 0.85:
        return None
    unit /= length
    best = None
    for i, into in ((0, unit), (1, -unit)):
        for corner, bisector in corners:
            offset = corner - p[i]
            distance = np.linalg.norm(offset)
            if distance * gsd > 1.15 or distance > 0.31 * length or into @ bisector < 0.92:
                continue
            # A learnt tip must already point towards this recess.
            residual = abs(offset @ np.array([-into[1], into[0]]))
            if residual * gsd > 0.62:
                continue
            cost = distance * gsd + (1 - into @ bisector) * 4
            if best is None or cost < best[0]:
                best = cost, i, corner, bisector
    if best is not None:
        _, i, corner, bisector = best
        p[i] = corner
        d = p[1 - i] - corner
        # A near-bisecting trace can borrow direction from both adjoining eaves.
        if (d @ bisector) / max(np.linalg.norm(d), 1e-6) > 0.966:
            p[1 - i] += 0.72 * ((d @ bisector) * bisector - d)
        unit = (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])
    for i, sign in ((0, -1), (1, 1)):
        tip = Point(p[i])
        if not roof.covers(tip):
            continue
        limit = min(0.78 / gsd, length * 0.30)
        if tip.distance(roof.boundary) > limit:
            continue
        hit = LineString([p[i], p[i] + sign * unit * limit]).intersection(roof.boundary)
        if not hit.is_empty:
            p[i] = nearest_points(tip, hit)[1].coords[0]
    candidate = LineString(p)
    if not roof.covers(candidate):
        cut = candidate.intersection(roof)
        parts = [
            part
            for part in getattr(cut, "geoms", [cut])
            if part.geom_type == "LineString" and not part.is_empty
        ]
        if not parts:
            return None
        piece = max(parts, key=lambda part: part.length)
        if piece.length < 0.67 * candidate.length:
            return None
        p = np.array([piece.coords[0], piece.coords[-1]])
    if np.linalg.norm(p[1] - p[0]) * gsd < 0.85:
        return None
    return p


def duplicate(a, b, gsd):
    da, db = a[1] - a[0], b[1] - b[0]
    la, lb = np.linalg.norm(da), np.linalg.norm(db)
    direction = da / la
    if abs(direction @ db / lb) < 0.951:
        return False
    bp = (b - a[0]) @ direction
    overlap = min(la, max(bp)) - max(0, min(bp))
    across = np.abs((b - a[0]) @ np.array([-direction[1], direction[0]]))
    return overlap > 0.42 * min(la, lb) and across.mean() * gsd < 0.6


def decode(m, chip, origin, step, roof, gsd):
    centers = m[0]
    mask = chip[1::2, 1::2, 3] > 0
    maxima = (centers == cv2.dilate(centers, np.ones((5, 5), np.uint8))) & mask & (centers >= 0.18)
    yy, xx = np.nonzero(maxima)
    order = np.argsort(-centers[yy, xx], kind="stable")[:22]
    peaks = []
    corners = receivers(roof, gsd)
    for k in order:
        fit = fit_peak(m, int(xx[k]), int(yy[k]))
        if fit is None:
            continue
        line, score = fit
        p = bound_line(line * step + origin, roof, gsd, corners)
        if p is not None:
            peaks.append((score, p))
    result, seen = [], []
    for score, p in sorted(peaks, key=lambda pair: -pair[0]):
        if any(duplicate(p, other, gsd) for other in seen):
            continue
        seen.append(p)
        result.append(
            dict(
                id=f"direct-valley-{len(result) + 1}",
                kind="valley",
                source="directValleyNet",
                points=p.round(4).tolist(),
                score=round(score, 6),
            )
        )
    return result


def candidates(photo, roof, gsd, engine):
    chip, origin, step = roof_chip(photo, roof, gsd)
    return decode(fields(chip, engine), chip, origin, step, roof, gsd)


@lru_cache(maxsize=2)
def registered(raw):
    card = json.loads(raw)
    path = REGISTRATION.with_name(card["onnxFile"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != card["checkpointSha256"]:
        raise ValueError("Direct valley weights do not match the registered model")
    return session(path), card


def deployed():
    return registered(REGISTRATION.read_bytes())


def predict(photo, roof, gsd):
    engine, card = deployed()
    lines = [
        line for line in candidates(photo, roof, gsd, engine) if line["score"] >= card["threshold"]
    ]
    return dict(
        version="direct-valleys-v8",
        checkpointSha256=card["checkpointSha256"],
        status="predicted" if lines else "no_supported_lines",
        lines=lines,
        visibleSeams=[],
    )
