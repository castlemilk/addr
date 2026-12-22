"""Estimate placement and eave offsets on the native photo, never against a target."""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely import Polygon
from shapely.geometry.polygon import orient

from . import roof_level_profiles as profile
from .roof_eave_pixels import norm

GRID = 0.125
RADIUS = 34
DX = np.arange(-RADIUS, RADIUS + 1) * GRID
SLANT = np.tan(np.deg2rad(np.arange(-12, 12.1, 2)))
SEARCH = (
    np.stack(np.meshgrid(np.arange(-20, 21), np.arange(-20, 21)), axis=-1).reshape(-1, 2) * GRID
)


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


@dataclass
class Edge:
    index: int
    length: float
    u: np.ndarray
    n: np.ndarray
    distance: np.ndarray
    evidence: np.ndarray
    at: np.ndarray
    best: np.ndarray


def scan(p, rgb, g, models):
    if (
        p.is_empty
        or not p.is_valid
        or g <= 0
        or not np.isfinite(g)
        or rgb.ndim != 3
        or rgb.shape[2] != 3
    ):
        raise ValueError("Invalid aerial evidence")
    a = np.asarray(orient(p).exterior.coords)
    spans = np.diff(a, axis=0)
    lengths = norm(spans) * g
    keep = np.where(lengths >= 1.45)[0]
    if len(keep) < 3 or len(keep) > 32:
        return []
    pts = []
    normals = []
    length = []
    meta = []
    for i in keep:
        L = lengths[i]
        u = spans[i] * g / L
        n = np.array([u[1], -u[0]])
        k = int(np.clip(round(L / 0.60), 6, 19))
        t = (np.linspace(0.09, 0.91, k) - 0.5) * L
        mid = (a[i] + a[i + 1]) * 0.5
        pts.append((mid + (t[:, None, None] * u + DX[None, :, None] * n) / g).reshape(-1, 2))
        normals.append(np.tile(n, (len(pts[-1]), 1)))
        length.append(k)
        meta.append((i, L, u, n, t))
    z = np.vstack(pts)
    features = profile.classify(models, rgb, g, z, np.vstack(normals))
    border = np.min(np.minimum(z, np.array(rgb.shape[1::-1]) - z), axis=1)
    features[border * g < 0.85] = 0
    vol = features.reshape(-1, len(DX), 5)
    # A single bright gutter or deep shadow cannot vote for the whole span.
    edge = vol[:, :, 0] * 0.75 + np.minimum(1, vol[:, :, 2] / 95) * 0.25
    vol[:, :, 0] = cv2.GaussianBlur(edge, (5, 1), 0.75)
    result = []
    for m, v in zip(meta, np.split(vol, np.cumsum(length)[:-1]), strict=True):
        i, L, u, n, t = m
        idx = np.rint(DX[None, :, None] / GRID + RADIUS + SLANT[:, None, None] * t / GRID).astype(
            int
        )
        value = v[np.arange(len(t)), np.clip(idx, 0, len(DX) - 1), 0]
        value[(idx < 0) | (idx >= len(DX))] = 0
        merit = value.mean(2) - 0.16 * value.std(2) - 0.30 * np.abs(SLANT[:, None])
        flat = merit[len(SLANT) // 2]
        result.append(Edge(int(i), float(L), u, n, t, v, flat, merit))
    return result


def offsets(edges):
    if not edges:
        return None
    n = np.stack([s.n for s in edges])
    weights = np.minimum(10, [s.length for s in edges])
    j = np.rint((n @ SEARCH.T) / GRID).astype(int) + RADIUS
    votes = np.stack([s.at for s in edges])[np.arange(len(n))[:, None], j]
    merit = (votes * weights[:, None]).sum(0) - weights.sum() * 0.014 * norm(SEARCH) ** 2
    win = merit.argmax()
    return SEARCH[win].copy()


def find(e, delta, limit=3.5):
    loc = e.n @ delta
    scores = e.best - 0.008 * (DX[None, :] - loc) ** 2
    scores[:, abs(DX - loc) > limit] = -np.inf
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    return float(DX[j] - loc), float(SLANT[i]), float(e.best[i, j])


def samples(e, delta, amount=0.0, slope=0.0):
    pos = e.n @ delta + amount + e.distance * slope
    j = np.clip(np.rint(pos / GRID).astype(int) + RADIUS, 0, len(DX) - 1)
    return e.evidence[np.arange(len(j)), j]


def frame(p):
    return np.asarray(orient(p).exterior.coords)[:-1]


def move(p, g, i, dist, slope=0.0):
    a = frame(p).copy()
    k = (i + 1) % len(a)
    span = a[k] - a[i]
    length = norm(span)
    if length * g < 0.5:
        return None
    u = span / length
    n = np.array([u[1], -u[0]])
    h = n - slope * u
    for v, other, sign in [(i, i - 1, -1), (k, (k + 1) % len(a), 1)]:
        d = a[other] - a[v]
        if norm(d) < 1e-6 or abs(d @ h) < 0.35 * norm(d):
            return None
        t = (dist / g + sign * length * 0.5 * slope) / (d @ h)
        if t > 0.90 or abs(t) * norm(d) * g > 4.25:
            return None
        a[v] += t * d
    if (a[k] - a[i]) @ u < 0.48 * length:
        return None
    q = Polygon(a, p.interiors)
    if not q.is_valid or not 0.64 * p.area <= q.area <= 1.36 * p.area:
        return None
    return q
