"""Use registered lighting changes and roof junctions when a valley passes through shade."""

import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point

from . import valley_branches
from . import valley_path_ranking as prior
from .small_roof_elbows import probabilities

VERSION = "shadow-valley-review-v1"
CARD = prior.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")


def roof_pixels(shape, roof, offset):
    mask = np.zeros(shape, np.uint8)
    for ring, value in [(roof.exterior, 1), *((r, 0) for r in roof.interiors)]:
        cv2.fillPoly(mask, [np.rint(np.asarray(ring.coords) - offset).astype(np.int32)], value)
    return mask.astype(bool)


def luminance(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def crop_bounds(photo, roof, g):
    lo = np.maximum([0, 0], np.floor(np.asarray(roof.bounds[:2]) - 2.2 / g).astype(int))
    hi = np.minimum(photo.size, np.ceil(np.asarray(roof.bounds[2:]) + 2.2 / g).astype(int))
    return lo, hi


def alternate_light(photo, views, roof, g):
    """Choose a whole registered exposure only when comparable surface has visibly more light."""
    if not views or views[0].size != photo.size:
        return False, dict(paired=False, primaryShade=0.0, alternateShade=0.0)
    lo, hi = crop_bounds(photo, roof, g)
    if min(hi - lo) < 5:
        return False, dict(paired=False, primaryShade=0.0, alternateShade=0.0)
    rgb = [np.asarray(x.crop((*lo, *hi)).convert("RGB")) for x in (photo, views[0])]
    mask = roof_pixels(rgb[0].shape[:2], roof, lo)
    mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if mask.sum() < 40:
        return False, dict(paired=False, primaryShade=0.0, alternateShade=0.0)
    lum = [cv2.GaussianBlur(luminance(a), (0, 0), max(0.7, 0.17 / g)) for a in rgb]
    # The brighter part of the roof calibrates the two exposure levels.
    # Using the median of the whole roof can normalize away a large cast shadow.
    high = np.array([np.percentile(y[mask], 87) for y in lum])
    gain = np.clip((high[1] + 6) / (high[0] + 6), 0.55, 1.8)
    log = np.log((lum[0] + 6) * gain / (lum[1] + 6))
    chrom = [(a.astype(float) + 5) / (a.sum(2, keepdims=True) + 15) for a in rgb]
    compatible = np.linalg.norm(chrom[0] - chrom[1], axis=2) < 0.135
    first = mask & compatible & (log < -0.40) & (lum[0] < high[0] * 0.69)
    second = mask & compatible & (log > 0.40) & (lum[1] < high[1] * 0.69)
    stable = mask & compatible & (abs(log) < 0.27)
    shares = [float(v.sum() / mask.sum()) for v in (first, second, stable)]
    a, b, common = shares
    swap = a >= 0.105 and a - b >= 0.072 and common >= 0.26 and high.min() >= 31
    return bool(swap), dict(paired=True, primaryShade=a, alternateShade=b, comparable=common)


def local_contrast(gray, g):
    # Log luminance retains small changes in the dark. Local normalization limits
    # the influence of a nearby brightly lit slope. This is a feature channel.
    log = np.log1p(gray)
    detail = log - cv2.GaussianBlur(log, (0, 0), max(2, 1.4 / g))
    return np.uint8(np.clip(128 + detail * 115, 0, 255))


def low_light(photo, roof, g):
    lo, hi = crop_bounds(photo, roof, g)
    if min(hi - lo) < 3:
        return 0.0
    gray = luminance(np.asarray(photo.crop((*lo, *hi)).convert("RGB")))
    values = gray[roof_pixels(gray.shape, roof, lo)]
    if not len(values):
        return 0.0
    return float(np.mean(values < min(80, 0.50 * np.percentile(values, 80))))


def runs(gray, g):
    det = cv2.createLineSegmentDetector().detect(gray)[0]
    if det is None:
        return np.empty((0, 2, 2))
    lines = det.reshape(-1, 2, 2).astype(float)
    length = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1) * g
    return lines[np.argsort(-length, kind="stable")[:75]][np.sort(length)[::-1][:75] >= 0.95]


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def photo_junctions(segments, g):
    """Nearby ends of two different directions also count when the shadow interrupts their meeting."""
    if len(segments) < 2:
        return np.empty((0, 2))
    i, j = np.triu_indices(len(segments), 1)
    a, b = segments[i, 0], segments[j, 0]
    u, v = segments[i, 1] - a, segments[j, 1] - b
    ll = np.linalg.norm(u, axis=1) * g
    rr = np.linalg.norm(v, axis=1) * g
    den = cross2(u, v)
    ok = np.abs(den) * g * g > 0.32 * ll * rr
    den = np.where(ok, den, 1)
    t = cross2(b - a, v) / den
    s = cross2(b - a, u) / den
    ok &= (t * ll >= -0.56) & ((t - 1) * ll <= 0.56) & (s * rr >= -0.56) & ((s - 1) * rr <= 0.56)
    # A texture crossing in the middle of both edges has no supported roof endpoint.
    ok &= (np.minimum(abs(t), abs(t - 1)) * ll < 0.78) | (
        np.minimum(abs(s), abs(s - 1)) * rr < 0.78
    )
    return (a + u * t[:, None])[ok]


def attachments(roof, g, records, offset):
    simple, _, _, _ = valley_branches._outline(roof, g)
    skeleton = valley_branches._skeleton(simple, np.zeros(2), g)
    candidates = []
    for k, (_, _, segments, _) in enumerate(records):
        points = photo_junctions(segments, g) + offset
        candidates.extend((p, k) for p in points)
    candidates.extend((p, 3) for p in skeleton.reshape(-1, 2))
    if not candidates:
        return np.empty((0, 2)), np.empty((0, 4))
    p = np.asarray([v for v, _ in candidates])
    roles = np.array([k for _, k in candidates])
    grid = np.rint(p * g / 0.23).astype(int)
    _, ix, inv = np.unique(grid, axis=0, return_index=True, return_inverse=True)
    flags = np.zeros((len(ix), 4))
    np.maximum.at(flags, (inv, roles), 1)
    return p[ix], flags


def observation(photo, roof, g, options, *, views=(), existing=()):
    """Compare each original line with bounded, straight continuations to real candidate junctions.

    All geometry is in native photo pixels. Parent indices always identify a
    specific candidate, so extending one line cannot add another parallel line.
    """
    p = np.asarray(options, float).reshape(-1, 2, 2)
    if not len(p):
        return np.empty((0, 2, 2)), np.empty(0, int), np.empty((0, 0), np.float32), np.empty((0, 2))
    lo, hi = crop_bounds(photo, roof, g)
    mask = roof_pixels(tuple((hi - lo)[::-1]), roof, lo)
    records = []
    for img in (photo, *views[:1]):
        rgb = np.asarray(img.crop((*lo, *hi)).convert("RGB"))
        lum = luminance(rgb)
        contrast = local_contrast(lum, g)
        rgb_log = np.log(rgb.astype(np.float32) + 5)
        chroma = rgb_log - rgb_log.mean(2, keepdims=True)
        ref = max(32, np.percentile(lum[mask], 80)) if mask.any() else 100
        raw = runs(np.uint8(lum), g)
        records.append((lum / ref, chroma, raw, contrast.astype(np.float32) / 128.0 - 1))
    # A junction recovered by local contrast is dependent on the first photograph.
    # The second date is kept as a separate indicator.
    normalized = np.uint8(np.rint((records[0][3] + 1) * 128))
    augmented = (records[0][0], records[0][1], runs(normalized, g), records[0][3])
    channels = [records[0], augmented, *records[1:]]
    points, types = attachments(roof, g, channels, lo)
    pairs = p.tolist()
    parent = list(range(len(p)))
    src = [np.zeros(4) for _ in p]
    inside = roof.buffer(0.001 / g)
    boundary = roof.boundary
    previous = np.asarray(existing, float).reshape(-1, 2, 2)
    old = [("valley", q, 1.0) for q in previous]
    from .roof_valley_face_cuts import occupied

    for i, (a, b) in enumerate(p):
        d = b - a
        length = np.linalg.norm(d) * g
        if (
            length < 1.35
            or length > 17
            or not len(points)
            or boundary.distance(Point(a)) * g > 1.15
        ):
            continue
        d = d / (length / g)
        v = (points - a) * g
        dist = np.linalg.norm(v, axis=1)
        angle = (v @ d) / np.maximum(0.001, dist)
        safe = (
            (angle >= 0.958) & (dist > length + 0.45) & (dist < min(21, length * 2.9, length + 7.4))
        )
        idx = np.flatnonzero(safe)
        if not len(idx):
            continue
        # Keep distinct endpoint locations and different extension lengths.
        priority = (
            1.25 * types[idx, 3]
            + types[idx, 2] * 0.85
            + 0.35 * (types[idx, :3].sum(1) > 1)
            + 2.5 * angle[idx]
            - 0.025 * abs(dist[idx] - 1.65 * length)
        )
        accepted = []
        for j in idx[np.argsort(-priority, kind="stable")]:
            end = points[j]
            line = np.array([a, end])
            if (
                any(np.linalg.norm(end - e) * g < 0.53 for e in accepted)
                or boundary.distance(Point(end)) * g < 0.53
                or not inside.covers(LineString(line))
                or occupied(line, old, g)
            ):
                continue
            pairs.append(line)
            parent.append(i)
            src.append(types[j])
            accepted.append(end)
            if len(accepted) >= 8:
                break
    pairs = np.asarray(pairs)
    parent = np.asarray(parent, int)
    src = np.asarray(src)
    ray = pairs[:, 1] - pairs[:, 0]
    length = np.linalg.norm(ray, axis=1).clip(0.01)
    u = ray / length[:, None]
    normal = u[:, ::-1] * [-1, 1]
    oldray = p[parent, 1] - p[parent, 0]
    oldlen = np.linalg.norm(oldray, axis=1).clip(0.01)
    # The training heads see the absolute geometry, never which end was marked in a survey.
    base = [
        length * g,
        oldlen * g,
        np.einsum("ij,ij->i", u, oldray / oldlen[:, None]),
        length / oldlen,
        *src.T,
    ]
    if len(points):
        for col in types.T:
            pts = points[col > 0]
            base.append(
                np.minimum(8, cKDTree(pts).query(pairs[:, 1])[0] * g)
                if len(pts)
                else np.full(len(pairs), 8.0)
            )
    else:
        base += [np.full(len(pairs), 8.0) for _ in range(4)]
    base.extend([np.array([boundary.distance(Point(v)) * g for v in pairs[:, i]]) for i in (0, 1)])
    ts = np.linspace(0.08, 0.94, 13)
    centers = (pairs[:, :1] - lo) + ts[None, :, None] * ray[:, None]
    ex = (pairs[:, 1] - lo)[:, None] + np.array([0.34, 0.75, 1.10])[None, :, None] * u[:, None] / g
    combined = np.concatenate([centers, ex], axis=1)
    widths = np.array([-0.85, -0.36, 0, 0.36, 0.85])
    grid = combined[:, :, None] + normal[:, None, None] * widths[None, None, :, None] / g
    f = []
    dark = []
    photometry = []
    for lum, chroma, _, contrast in records:
        y = prior.samples(lum, grid)
        c = prior.samples(chroma, grid)
        z = prior.samples(contrast, grid)
        raw = np.log((0.06 + y[:, :, 4]) / (0.06 + y[:, :, 0]))
        small = z[:, :, 3] - z[:, :, 1]
        colour = np.linalg.norm(c[:, :, 3] - c[:, :, 1], axis=2)
        darkness = np.min(y[:, :13, [1, 2, 3]], axis=2) < 0.51
        cols = []
        for sl in (slice(0, 13), slice(0, 6), slice(7, 13), slice(13, None)):
            for a in (raw[:, sl], small[:, sl]):
                cols.extend([np.abs(np.mean(a, 1)), np.mean(abs(a), 1), np.mean(a > 0, 1)])
            cols.extend([np.mean(colour[:, sl], 1), np.mean(np.min(y[:, sl], axis=2), 1)])
        cols.extend([darkness.mean(1), np.std(darkness, axis=1)])
        dark.append(darkness.mean(1))
        f.append(np.column_stack(cols))
        photometry.append(np.stack([raw[:, :13], small[:, :13], np.min(y[:, :13], axis=2)], axis=2))
    if len(f) == 1:
        f.append(f[0])
        photometry.append(photometry[0])
    t0, t1 = photometry
    temporal = np.column_stack(
        [
            np.mean(abs(t0 - t1), 1),
            np.mean(np.sign(t0[:, :, :2]) == np.sign(t1[:, :, :2]), 1),
            np.mean((t0[:, :, 2] < 0.50) & (t1[:, :, 2] > 0.72), 1),
            np.mean((t1[:, :, 2] < 0.50) & (t0[:, :, 2] > 0.72), 1),
        ]
    )
    transient = np.mean(
        (abs(t0[:, :, 0]) > 0.44)
        & (abs(t1[:, :, 0]) < 0.24)
        & (t0[:, :, 2] < 0.60)
        & (t1[:, :, 2] - t0[:, :, 2] > 0.12),
        axis=1,
    )
    x = np.column_stack(
        [
            *base,
            (f[0] + f[1]) / 2,
            abs(f[0] - f[1]),
            temporal,
            transient,
            np.full(len(pairs), len(records) == 2),
        ]
    )
    return pairs, parent, x.astype(np.float32), np.column_stack([dark[0], transient])


@lru_cache(maxsize=1)
def registered():
    c = json.loads(CARD.read_bytes())
    raw = WEIGHTS.read_bytes()
    if (
        c["version"] != VERSION
        or c["weights"] != hashlib.sha256(raw).hexdigest()
        or c["engine"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        or c["parent"] != hashlib.sha256(prior.CARD.read_bytes()).hexdigest()
    ):
        raise ValueError("Shadow valley model changed after registration")
    with np.load(io.BytesIO(raw), allow_pickle=False) as w:
        heads = {
            key: {n.removeprefix(key + "_"): w[n] for n in w.files if n.startswith(key + "_")}
            for key in ("valley", "extent")
        }
    return heads, c


def evidence(x, heads):
    return (
        np.column_stack([probabilities(x, heads[k]) for k in ("valley", "extent")])
        if len(x)
        else np.empty((0, 2))
    )


def select(pairs, parent, dark, prob, score, policy):
    n = len(score)
    idx = np.arange(n)
    out = np.array(score, copy=True)
    if not n:
        return idx, out
    strength = 0.4 * prob[:, 0] + 0.6 * prob[:, 1]
    for j in range(n):
        if dark[j, 0] < policy["minDark"]:
            continue
        candidates = np.flatnonzero((parent == j) & (np.arange(len(parent)) >= n))
        if len(candidates):
            best = candidates[np.argmax(strength[candidates])]
            if (
                strength[best] >= policy["minimum"]
                and strength[best] - strength[j] >= policy["gain"]
            ):
                idx[j] = best
        if policy["veto"] and dark[j, 1] >= 0.39 and prob[j, 0] < policy["veto"] and idx[j] == j:
            out[j] *= policy["discount"]
    return idx, out
