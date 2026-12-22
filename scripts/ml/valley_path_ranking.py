"""Rank an existing missing-valley path by the roof surfaces and junctions around it."""

import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point

from . import eave_valley_paths as prior
from .small_roof_elbows import probabilities

VERSION = "valley-path-ranking-v2"
WEIGHTS = prior.WEIGHTS.with_name(VERSION + ".npz")
CARD = WEIGHTS.with_suffix(".json")


def samples(raster, xy):
    shape = xy.shape
    uv = xy.reshape(-1, 2).astype(np.float32)
    # OpenCV's remap has a 32767-pixel dimension limit.
    blocks = []
    for start in range(0, len(uv), 16000):
        block = uv[start : start + 16000]
        result = cv2.remap(
            raster, block[:, 0:1], block[:, 1:2], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        blocks.append(result[:, 0])
    return np.concatenate(blocks).reshape((*shape[:-1], *raster.shape[2:]))


def rectangular_support(p, runs):
    """Find a second parallel side and perpendicular ends around the proposed crease, in metres."""
    if not len(runs):
        return [0.0] * 8
    a, b = p
    size = max(1e-6, np.linalg.norm(b - a))
    u = (b - a) / size
    normal = u[::-1] * [-1, 1]
    along = (runs - a) @ u
    across = (runs - a) @ normal
    span = np.linalg.norm(runs[:, 1] - runs[:, 0], axis=1).clip(0.001)
    align = np.abs((runs[:, 1] - runs[:, 0]) @ u) / span
    overlap = np.maximum(0, np.minimum(size, along.max(1)) - np.maximum(0, along.min(1))) / size
    direct = (align > 0.96) & (np.abs(across.mean(1)) < 0.32)
    parallel = (
        (align > 0.966)
        & (np.abs(across.mean(1)) > 0.40)
        & (np.abs(across.mean(1)) < 4.2)
        & (overlap > 0.25)
    )
    strength = float(overlap[parallel].max(initial=0))
    closed = 0.0
    caps = np.zeros(2)
    for i in np.flatnonzero(parallel):
        side = across[i].mean()
        near = across * np.sign(side)
        cap_share = np.maximum(
            0, np.minimum(abs(side), near.max(1)) - np.maximum(0, near.min(1))
        ) / abs(side)
        extent = along.mean(1)
        orthogonal = align < 0.24
        for j, end in enumerate((0, size)):
            usable = orthogonal & (np.abs(extent - end) < 0.57)
            caps[j] = max(caps[j], cap_share[usable].max(initial=0))
        closes = [
            cap_share[orthogonal & (np.abs(extent - end) < 0.57)].max(initial=0)
            for end in (0, size)
        ]
        closed = max(closed, float(min(closes) * overlap[i]))
    ends = []
    for v in p:
        gap = np.linalg.norm(runs - v, axis=2).min(axis=1)
        ends.append(min(6, int(((gap < 0.68) & (align < 0.88) & (span > 0.8)).sum())))
    return [
        float(overlap[direct].max(initial=0)),
        strength,
        closed,
        min(caps),
        max(caps),
        min(6, parallel.sum()),
        *ends,
    ]


def side_features(photo, roof, g, paths):
    """Compare a narrow painted stripe or panel with a wider continuing change of roof plane."""
    lo = np.maximum([0, 0], np.floor(np.asarray(roof.bounds[:2]) - 4.7 / g).astype(int))
    hi = np.minimum(photo.size, np.ceil(np.asarray(roof.bounds[2:]) + 4.7 / g).astype(int))
    rgb = np.asarray(photo.crop((*lo, *hi)).convert("RGB"))
    xy = np.asarray(paths, dtype=float) - lo
    delta = xy[:, 1] - xy[:, 0]
    lengths = np.linalg.norm(delta, axis=1).clip(0.001)
    unit = delta / lengths[:, None]
    normal = unit[:, ::-1] * [-1, 1]
    stations = xy[:, :1] + np.linspace(0.12, 0.88, 9)[None, :, None] * delta[:, None]
    widths = np.array([-0.18, 0.18, -0.48, 0.48, -0.95, 0.95, -1.65, 1.65, -2.65, 2.65])
    probes = stations[:, :, None] + normal[:, None, None, :] * widths[None, None, :, None] / g
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lum = lab[:, :, 0] / 255
    low = cv2.GaussianBlur(lum, (0, 0), max(0.8, 0.32 / g))
    texture = cv2.GaussianBlur(np.abs(lum - low), (0, 0), max(0.8, 0.27 / g))
    sx = cv2.Sobel(low, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(low, cv2.CV_32F, 0, 1, ksize=3)
    tonal = samples(lab, probes)
    mid = np.median(tonal, axis=1)
    diffs = tonal[:, :, 1::2] - tonal[:, :, ::2]
    central = diffs[:, :, 1, 0]
    sign = np.sign(np.median(central, axis=1))
    texture_samples = samples(texture, probes)
    cols = []
    for i in (0, 1, 2, 3, 4):
        fold = diffs[:, :, i]
        signed = fold[:, :, 0] * sign[:, None]
        chroma = np.linalg.norm(fold[:, :, 1:], axis=2)
        cols.extend(
            [
                np.median(signed, 1),
                np.quantile(signed, 0.15, axis=1),
                np.median(chroma, 1),
                np.median(texture_samples[:, :, 2 * i : 2 * i + 2], axis=(1, 2)),
                np.abs(
                    np.median(
                        texture_samples[:, :, 2 * i + 1] - texture_samples[:, :, 2 * i], axis=1
                    )
                ),
            ]
        )
    for i in (0, 1):
        cols.extend(
            [
                np.linalg.norm(mid[:, i + 6] - mid[:, i + 2], axis=1),
                np.linalg.norm(mid[:, i + 8] - mid[:, i + 2], axis=1),
                np.median(np.abs(tonal[:, 1:, i + 4, 0] - tonal[:, :-1, i + 4, 0]), axis=1),
            ]
        )
    dx, dy = samples(sx, probes[:, :, 4:8]), samples(sy, probes[:, :, 4:8])
    for flank in (slice(0, None, 2), slice(1, None, 2)):
        xx, yy = dx[:, :, flank], dy[:, :, flank]
        tang = xx * unit[:, None, None, 0] + yy * unit[:, None, None, 1]
        cross = xx * normal[:, None, None, 0] + yy * normal[:, None, None, 1]
        cols.extend(
            [np.mean(tang**2 - cross**2, axis=(1, 2)), np.mean(2 * tang * cross, axis=(1, 2))]
        )
    mask = np.zeros(lum.shape, np.uint8)
    for ring, colour in [(roof.exterior, 1), *[(h, 0) for h in roof.interiors]]:
        cv2.fillPoly(mask, [np.rint(np.asarray(ring.coords) - lo).astype(np.int32)], colour)
    interior = samples(mask.astype(np.float32), probes)
    for j in (1, 3, 4):
        cols.append(np.mean(np.min(interior[:, :, 2 * j : 2 * j + 2], axis=2), axis=1))
    border = roof.boundary
    end_cols = []
    for p in paths:
        end_cols.append([border.distance(Point(v)) * g for v in (p[0], p[1], np.mean(p, axis=0))])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detected = cv2.createLineSegmentDetector().detect(gray)[0]
    runs = np.empty((0, 2, 2)) if detected is None else detected.reshape(-1, 2, 2) * g
    size = np.linalg.norm(runs[:, 1] - runs[:, 0], axis=1)
    runs = runs[np.flatnonzero(size >= 0.68)[np.argsort(-size[size >= 0.68], kind="stable")[:240]]]
    rect = [rectangular_support(p * g, runs) for p in xy]
    return np.column_stack([*cols, end_cols, rect]).astype(np.float32)


def context(photo, native_roof, g, paths, *, views=()):
    primary = side_features(photo, native_roof, g, paths)
    second = side_features(views[0], native_roof, g, paths) if views else primary
    return np.column_stack(
        [(primary + second) * 0.5, np.abs(primary - second), np.full(len(paths), bool(views))]
    ).astype(np.float32)


def pair_wins(x, location, head):
    """Compare each path to the strongest alternatives on this roof."""
    if len(x) < 2:
        return np.full(len(x), 0.5)
    top = np.argsort(-location, kind="stable")[:8]
    left = np.repeat(np.arange(len(x)), len(top))
    right = np.tile(top, len(x))
    value = probabilities(x[left] - x[right], head).reshape(len(x), -1)
    mask = np.arange(len(x))[:, None] != top
    return np.sum(value * mask, axis=1) / mask.sum(axis=1).clip(1)


@lru_cache(maxsize=1)
def registered():
    card = json.loads(CARD.read_bytes())
    raw = WEIGHTS.read_bytes()
    if (
        card["version"] != VERSION
        or hashlib.sha256(raw).hexdigest() != card["weights"]
        or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != card["engine"]
        or hashlib.sha256(prior.WEIGHTS.read_bytes()).hexdigest() != card["priorWeights"]
        or hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest() != card["priorEngine"]
    ):
        raise ValueError("Valley path ranker or parent changed")
    with np.load(io.BytesIO(raw), allow_pickle=False) as w:
        heads = {
            key: {n.removeprefix(key + "_"): w[n] for n in w.files if n.startswith(key + "_")}
            for key in ("location", "physics", "compare")
        }
    return heads, card


def components(original, extra, prior_scores, heads):
    x = np.column_stack([original, extra])
    absolute = probabilities(x, heads["location"])
    physical = probabilities(extra, heads["physics"])
    within = pair_wins(x, absolute, heads["compare"])
    return np.column_stack([prior_scores, absolute, physical, within])


def combine(parts, weights):
    p = np.clip(parts, 0.001, 0.999)
    return 1 / (1 + np.exp(-(np.log(p) - np.log1p(-p)) @ np.asarray(weights)))
