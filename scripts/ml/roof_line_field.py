"""Trace typed roof creases from a registered RGB image and its eave."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

SIZE = 128
KINDS = ("ridge", "hip", "valley")
VERSION = "roof-line-field-v1"
CARD = Path(__file__).parent / "data/fold-model" / (VERSION + ".json")


def chip(photo, roof, g):
    """Return RGB and eave in one metric-preserving square frame, including courtyard holes."""
    if (
        roof.geom_type != "Polygon"
        or not roof.is_valid
        or roof.is_empty
        or not np.isfinite(g)
        or g <= 0
    ):
        raise ValueError("A valid roof polygon and positive metres per pixel are required")
    lo, hi = np.asarray(roof.bounds).reshape(2, 2)
    span = (hi - lo).max()
    step = (span + 2 * max(1.5 / g, 0.055 * span)) / SIZE
    origin = (lo + hi - (SIZE - 1) * step) / 2
    # Use a native source window even on large city mosaics.
    low = np.maximum(0, np.floor(origin - 2).astype(int))
    high = np.minimum(photo.size, np.ceil(origin + SIZE * step + 2).astype(int))
    if min(high - low) < 2:
        raise ValueError("Roof does not intersect the photograph")
    crop = np.asarray(photo.crop((*low, *high)).convert("RGB"))
    x, y = origin - low
    matrix = np.array([[step, 0, x], [0, step, y]])
    rgb = cv2.warpAffine(crop, matrix, (SIZE, SIZE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    mask = np.zeros((SIZE, SIZE), np.uint8)
    for ring, value in [(roof.exterior, 255), *((h, 0) for h in roof.interiors)]:
        points = np.rint((np.array(ring.coords) - origin) / step * 16).astype(np.int32)
        cv2.fillPoly(mask, [points], value, shift=4)
    return np.dstack((rgb, mask)), origin, step


@lru_cache(maxsize=2)
def _session(model_file, sha):
    import onnxruntime as ort

    raw = Path(model_file).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("Roof-line weights differ from the model card")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(raw, sess_options=opts, providers=["CPUExecutionProvider"])


def registered():
    card = json.loads(CARD.read_bytes())
    if (
        card["version"] != VERSION
        or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != card["engine"]
    ):
        raise ValueError("Roof-line engine differs from the model card")
    return _session(CARD.with_suffix(".onnx"), card["weights"]), card


def maps(session, pixels):
    x = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    return session.run(None, {"roof": x})[0][0]


def _sample(field, xy):
    flat = np.ascontiguousarray(xy.reshape(-1, 2), dtype=np.float32)
    # Avoid OpenCV's signed-short dimension limit for large candidate sets.
    pieces = [
        cv2.remap(
            field,
            pts[:, 0, None],
            pts[:, 1, None],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).ravel()
        for pts in np.array_split(flat, 1 + len(flat) // 30000)
    ]
    return np.concatenate(pieces).reshape(xy.shape[:-1])


def _junctions(p, roof, origin, step, metres, prior):
    from shapely.geometry import Point
    from shapely.ops import nearest_points

    peaks = cv2.dilate(p, np.ones((7, 7), np.uint8))
    yy, xx = np.nonzero((p >= peaks - 1e-7) & (p > 0.105))
    candidates = []
    for i in np.argsort(-p[yy, xx])[:95]:
        x, y = xx[i], yy[i]
        x0, y0 = max(0, x - 2), max(0, y - 2)
        patch = p[y0 : y + 3, x0 : x + 3]
        gy, gx = np.indices(patch.shape)
        w = np.maximum(0, patch - 0.38 * patch.max()) ** 2
        point = np.array([x0 + (gx * w).sum() / w.sum(), y0 + (gy * w).sum() / w.sum()])
        point = Point(point * step + origin)
        # Roof boundary supervision is more reliable than a subpixel extension outside the roof.
        if point.distance(roof) > 0.42 * step / metres:
            continue
        boundary = roof.boundary
        if point.distance(boundary) < 0.34 * step / metres:
            point = nearest_points(boundary, point)[0]
        candidates.append((np.array(point.coords[0]), float(p[y, x])))
    for line in prior:
        for point in np.asarray(line["points"]):
            candidates.append((point, float(_sample(p, ((point - origin) / step)[None])[0])))
    simple = roof.simplify(0.25 * step / metres, preserve_topology=True)
    for ring in [simple.exterior, *simple.interiors]:
        pts = np.asarray(ring.coords)[:-1]
        if len(pts) > 170:
            continue
        for i, point in enumerate(pts):
            a, b = pts[i - 1] - point, pts[(i + 1) % len(pts)] - point
            if np.dot(a, b) / max(1e-7, np.linalg.norm(a) * np.linalg.norm(b)) < -0.955:
                continue
            if np.linalg.norm(b) * metres / step > 3:
                mid = point + b / 2
                candidates.append((mid, float(_sample(p, ((mid - origin) / step)[None])[0])))
            candidates.append((point, float(_sample(p, ((point - origin) / step)[None])[0])))
    chosen = []
    for point, score in candidates:
        q = (point - origin) / step
        if all(np.linalg.norm(q - r[0]) > max(2.35, 0.38 / metres) for r in chosen):
            chosen.append((q, score))
        if len(chosen) >= 85:
            break
    return chosen


def segment_features(raw, pixels, roof, origin, step, g, prior):
    """Join predicted endpoints along a continuously supported, correctly oriented crease."""
    from shapely import covers, distance, linestrings, points

    metres = step * g
    probs = 1 / (1 + np.exp(-np.clip(raw[:4], -22, 22)))
    if np.ptp(probs[:3], axis=(1, 2)).max() < 0.03 or probs[3].max() < 0.12:
        return np.empty((0, 2, 2)), np.empty((0, 0), np.float32)
    nodes = _junctions(probs[3], roof, origin, step, metres, prior)
    if len(nodes) < 2:
        return np.empty((0, 2, 2)), np.empty((0, 0), np.float32)
    coords = np.array([n[0] for n in nodes])
    conf = np.array([n[1] for n in nodes])
    i, j = np.triu_indices(len(nodes), 1)
    d = coords[j] - coords[i]
    length = np.linalg.norm(d, axis=1)
    keep = (length * metres >= 1.4) & (length * metres <= 58)
    i, j, d, length = i[keep], j[keep], d[keep], length[keep]
    if not len(i):
        return np.empty((0, 2, 2)), np.empty((0, 0), np.float32)
    axis = d / length[:, None]
    normal = axis[:, ::-1] * [-1, 1]
    samples = coords[i, None] + np.linspace(0.07, 0.93, 23)[None, :, None] * d[:, None]
    fields = np.tanh(raw[4:])
    a, b = axis.T
    agreement = (
        (a * a - b * b)[:, None] * _sample(fields[0], samples)
        + (2 * a * b)[:, None] * _sample(fields[1], samples)
    ).mean(1)
    slopes = []
    for s in (-1, 1):
        flank = samples + s * max(2.3, 0.6 / metres) * normal[:, None]
        slopes.append(
            (
                _sample(fields[2], flank) * normal[:, :1]
                + _sample(fields[3], flank) * normal[:, 1:]
            ).mean(1)
        )
    # The sign of the change in cross-slope identifies a trough versus a crest.
    strength = np.clip((slopes[1] - slopes[0]) * 2, -1, 1)
    at = np.stack([conf[i], conf[j]])
    native = coords * step + origin
    edge = distance(roof.boundary, points(native)) * g
    # Concave outlets and convex corners have different surrounding occupied areas.
    soft = cv2.GaussianBlur(
        pixels[:, :, 3].astype(np.float32) / 255, (0, 0), max(1.5, 0.75 / metres)
    )
    occupancy = _sample(soft, coords)
    cols = [
        length * metres,
        length / SIZE,
        np.full(len(i), roof.area * g * g),
        agreement,
        strength,
        np.minimum(-slopes[0], slopes[1]),
        np.maximum(-slopes[0], slopes[1]),
        at.min(0),
        at.max(0),
        np.minimum(edge[i], edge[j]),
        np.maximum(edge[i], edge[j]),
        np.minimum(occupancy[i], occupancy[j]),
        np.maximum(occupancy[i], occupancy[j]),
    ]
    # A line aligned to a dominant eave, its diagonal, or neither.
    box = np.asarray(roof.minimum_rotated_rectangle.exterior.coords)[:3]
    side = box[1] - box[0]
    side = side / max(np.linalg.norm(side), 1e-8)
    cos = np.abs(axis @ side)
    cols.append(np.maximum(cos, np.sqrt(np.maximum(0, 1 - cos**2))))
    for p in probs[:3]:
        cols.extend(
            [np.full(len(i), np.percentile(p, 99.5)), np.full(len(i), float(np.mean(p > 0.45)))]
        )
    ring = np.asarray(roof.exterior.simplify(0.3 / g).coords)[:-1]
    if len(ring) >= 3:
        turns = np.roll(ring, -1, axis=0) - ring
        prev = np.roll(turns, 1, axis=0)
        cross = prev[:, 0] * turns[:, 1] - prev[:, 1] * turns[:, 0]
        signed = cross * (1 if roof.exterior.is_ccw else -1)
        for accept in (signed < -0.12 / g**2, signed > 0.12 / g**2):
            gap = (
                np.linalg.norm(native[:, None] - ring[None, accept], axis=2).min(1) * g
                if accept.any()
                else np.full(len(native), 25.0)
            )
            cols.extend(
                [
                    np.minimum(gap[i], gap[j]),
                    np.maximum(gap[i], gap[j]),
                    np.full(len(i), int(accept.sum())),
                ]
            )
    else:
        cols.extend([np.full(len(i), v) for v in (25, 25, 0, 25, 25, 0)])
    center_scores = []
    for p in probs[:3]:
        ev = _sample(p, samples)
        left = _sample(p, samples + normal[:, None] * max(1.5, 0.38 / metres))
        right = _sample(p, samples - normal[:, None] * max(1.5, 0.38 / metres))
        center = ev.mean(1)
        center_scores.append(center)
        cols.extend(
            [
                center,
                np.quantile(ev, 0.2, axis=1),
                np.quantile(ev, 0.8, axis=1),
                center - 0.5 * (left + right).mean(1),
                np.abs((left - right).mean(1)),
            ]
        )
    # Across-slope changes and along-slope height differences distinguish a hip from a ridge.
    along = (
        _sample(fields[2], samples) * axis[:, :1] + _sample(fields[3], samples) * axis[:, 1:]
    ).mean(1)
    cols.append(np.abs(along))
    cols.append(_sample(probs[3], samples[:, 5:-5]).max(1))
    gray = cv2.cvtColor(pixels[:, :, :3].copy(), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    for width in (0.24, 0.7, 1.3):
        side = normal[:, None] * max(1.1, width / metres)
        diff = _sample(gray, samples + side) - _sample(gray, samples - side)
        cols.extend([np.abs(diff.mean(1)), np.mean(np.abs(diff), axis=1), np.std(diff, axis=1)])
    data = np.column_stack(cols).astype(np.float32)
    xy = native[np.stack([i, j], axis=1)]
    potential = (np.max(center_scores, axis=0) > 0.09) & covers(
        roof.buffer(0.025 / g), linestrings(xy)
    )
    return xy[potential], data[potential]


def select(candidates, thresholds, g, *, prior=()):
    """Suppress variants of one crest while retaining distinct branches sharing a junction."""
    from shapely.geometry import LineString

    chosen = []
    geometry = []
    for idx, r in enumerate([*prior, *candidates]):
        previous = idx < len(prior)
        if not previous and r["score"] < thresholds[r["kind"]]:
            continue
        q = np.asarray(r["points"]) * g
        v = q[1] - q[0]
        length = np.linalg.norm(v)
        if length < 1e-6:
            continue
        axis = v / length
        line = LineString(q)
        conflict = False
        for p, u, size, other in [] if previous else geometry:
            if line.distance(other) > 0.72:
                continue
            aligned = abs(axis @ u)
            if aligned > 0.925:
                t = (p - q[0]) @ axis
                overlap = min(length, t.max()) - max(0, t.min())
                perp = abs((p.mean(0) - q.mean(0)) @ np.array([-axis[1], axis[0]]))
                if overlap > 0.32 * min(size, length) and perp < 0.7:
                    conflict = True
                    break
            if line.crosses(other):
                cross = line.intersection(other)
                if cross.geom_type == "Point":
                    near = np.linalg.norm(
                        np.concatenate([q, p]) - np.asarray(cross.coords[0]), axis=1
                    ).min()
                    if near > 0.4:
                        conflict = True
                        break
        if not conflict:
            if not previous:
                chosen.append(r)
            geometry.append((q, axis, length, line))
    return chosen


def observation(session, photo, roof, g, prior=()):
    pixels, origin, step = chip(photo, roof, g)
    raw = []
    for k in range(4):
        r = maps(session, np.rot90(pixels, k))
        r = np.rot90(r, -k, axes=(1, 2)).copy()
        if k % 2:
            r[4:6] *= -1
        gx, gy = r[6].copy(), r[7].copy()
        if k:
            r[6], r[7] = [(-gy, gx), (-gx, -gy), (gy, -gx)][k - 1]
        raw.append(r)
    return segment_features(np.mean(raw, axis=0), pixels, roof, origin, step, g, prior)


@lru_cache(maxsize=2)
def segment_heads(file, sha):
    import io

    raw = Path(file).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("Roof-line selector changed")
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        return {
            k: {n.removeprefix(k + "_"): f[n] for n in f.files if n.startswith(k + "_")}
            for k in KINDS
        }


def ranked(xy, features, heads):
    from .small_roof_elbows import probabilities

    if not len(xy):
        return []
    ps = np.array([probabilities(features, heads[k]) for k in KINDS])
    winners = ps.argmax(0)
    result = [
        dict(kind=KINDS[k], points=points.round(5).tolist(), score=round(float(ps[k, i]), 6))
        for i, (k, points) in enumerate(zip(winners, xy, strict=True))
    ]
    return sorted(result, key=lambda r: -r["score"])


def additions(photo, roof, g, prior, *, audit=None):
    session, card = registered()
    xy, features = observation(session, photo, roof, g, prior)
    heads = segment_heads(CARD.with_suffix(".npz"), card["selector"])
    pool = ranked(xy, features, heads)
    if audit is not None:
        audit.extend(pool)
    return select(pool, card["thresholds"], g, prior=prior)
