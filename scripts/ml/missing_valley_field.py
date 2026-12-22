"""Locate short, oriented valley instances in overlapping windows at a fixed ground scale."""

import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.special import expit

from .direct_valley_inference import session
from .direct_valleys import inputs

SIDE, GRID, BINS = 96, 48, 8
GSD = 0.24
ANGLE = np.pi / BINS
AXES = np.stack([np.cos(np.arange(BINS) * ANGLE), np.sin(np.arange(BINS) * ANGLE)], 1)
NORMALS = np.stack([-AXES[:, 1], AXES[:, 0]], 1)
VIEWS = ((False, False, False), (False, True, True), (True, True, False), (True, False, True))


def windows(photo, roof, g):
    """Use native registered pixels, including context beyond a small dormer or eave."""
    x0, y0, x1, y1 = roof.bounds
    step = GSD / g

    def starts(a, b):
        n = max(1, int(np.ceil(((b - a) / step - 68) / 52)) + 1)
        if n == 1:
            return [(a + b) / 2 - (SIDE - 1) * step / 2]
        return np.linspace(a - 13.5 * step, b - (SIDE - 14.5) * step, n)

    for y in starts(y0, y1):
        for x in starts(x0, x1):
            origin = np.array([x, y])
            mask = np.zeros((SIDE, SIDE), np.uint8)
            for j, ring in enumerate((roof.exterior, *roof.interiors)):
                pts = np.rint((np.asarray(ring.coords) - origin) * 16 / step).astype(np.int32)
                cv2.fillPoly(mask, [pts], 0 if j else 255, shift=4)
            if not mask.any():
                continue
            lo = np.floor(origin - 2).astype(int)
            hi = np.ceil(origin + SIDE * step + 2).astype(int)
            rgb = np.asarray(photo.crop((*lo, *hi)).convert("RGB"))
            matrix = np.array([[step, 0, x - lo[0]], [0, step, y - lo[1]]])
            rgb = cv2.warpAffine(
                rgb, matrix, (SIDE, SIDE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            )
            yield np.dstack((rgb, mask)), origin, step


def basis(tr, fy, fx):
    m = np.eye(2)[::-1] if tr else np.eye(2)
    m = np.diag([-1 if fx else 1, -1 if fy else 1]) @ m
    vec = AXES @ m.T
    idx = np.rint(np.arctan2(vec[:, 1], vec[:, 0]) / ANGLE).astype(int) % BINS
    sign = np.sign((vec * AXES[idx]).sum(1))
    return idx, sign, round(np.linalg.det(m)), m


def undo(raw, view):
    """Return the class, crease direction, two ends and slope to the source pixel frame."""
    tr, fy, fx = view
    z = raw[:, :, :: -1 if fy else 1, :: -1 if fx else 1]
    if tr:
        z = z.swapaxes(2, 3)
    j, sgn, det, m = basis(*view)
    first = z[:, : 6 * BINS].reshape(len(z), BINS, 6, GRID, GRID)[:, j].copy()
    first[:, :, 2] *= sgn[None, :, None, None]
    first[:, :, 3] *= (det * sgn)[None, :, None, None]
    first[:, :, 5] *= det
    slope = np.einsum("ij,bjhw->bihw", m.T, z[:, -2:])
    return np.concatenate([first.reshape(len(z), -1, GRID, GRID), slope], axis=1).astype(np.float32)


def infer(chips, weights):
    cropped = []
    for tr, fy, fx in VIEWS:
        a = chips.swapaxes(1, 2) if tr else chips
        cropped.append(a[:, :: -1 if fy else 1, :: -1 if fx else 1, :])
    engine = session(weights)
    out = []
    for block in np.array_split(
        np.concatenate(cropped), max(1, int(np.ceil(len(chips) * len(VIEWS) / 48)))
    ):
        out.append(engine.run(["branches"], {"roof": inputs(block)})[0])
    views = np.split(np.concatenate(out), len(VIEWS))
    avg = np.mean([undo(r, v) for r, v in zip(views, VIEWS, strict=True)], axis=0)
    heads = avg[:, : 6 * BINS].reshape(-1, BINS, 6, GRID, GRID)
    heads[:, :, :2] = expit(heads[:, :, :2])
    return heads, avg[:, -2:]


def lines_at(values, xy, k):
    center = xy + 7 * (values[:, 2, None] * AXES[k] + values[:, 3, None] * NORMALS[k])
    angle = (k + np.clip(values[:, 5], -1, 1)) * ANGLE
    half = 4 * np.exp(np.clip(values[:, 4], -1.4, 1.8))
    v = half[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    return 2 * np.stack([center - v, center + v], 1) + 0.5


def proposals(head, mask):
    # A seam can vote even when its centre is obscured. Different orientation bins
    # can claim the same pixel where two dormer valleys meet.
    candidates = []
    for channel, limit, threshold in ((0, 26, 0.028), (1, 28, 0.065)):
        z = head[:, channel]
        maxima = (
            (z == maximum_filter(z, size=(1, 5, 5)))
            & (z >= threshold)
            & (mask[1::2, 1::2][None] > 0)
        )
        k, y, x = np.where(maxima)
        idx = np.argsort(-z[k, y, x], kind="stable")[:limit]
        k, y, x = k[idx], y[idx], x[idx]
        decoded = lines_at(head[k, :, y, x], np.stack([x, y], 1), k)
        for line, s in zip(decoded, z[k, y, x], strict=True):
            candidates.append((line, float(s), channel))
    return candidates
