"""Fit straight runs and elbow positions jointly across an oriented surface."""

import cv2
import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from . import roof_connected_eaves as m
from . import roof_surface_repair as base


def network_inputs(p, rgb, g):
    matrix, axes = m.scene(p, rgb, g)
    r = m.warp(p, matrix)
    image = m.photo(rgb, matrix)
    prior = m.mask(r, image.shape)
    return (image, prior), (r, matrix, axes)


def solve(cost, change):
    """Exact minimum for a sequence of constant-depth runs. Each break pays for a return."""
    total = cost[:, 0].copy()
    back = np.empty(cost.shape, np.int32)
    states = np.arange(len(total))
    for k in range(1, cost.shape[1]):
        j = total.argmin()
        switch = total[j] + change
        back[:, k] = np.where(total > switch, j, states)
        total = np.minimum(total, switch) + cost[:, k]
    trace = np.empty(cost.shape[1], np.int32)
    trace[-1] = total.argmin()
    for i in range(len(trace) - 1, 0, -1):
        trace[i - 1] = back[trace[i], i]
    return trace


def profile(fg, edge, photo_edge, scale, penalty):
    rows, cols = fg.shape
    z = fg > 0.45
    ok = z.sum(0) >= 3
    if ok.sum() < 3:
        return np.zeros_like(z)
    # Search the full depth of the roof at every position. Missing foliage evidence is neutral.
    y = np.arange(rows)[:, None]
    lower = rows - 1 - z[::-1].argmax(0)
    start = z.argmax(0)
    d = np.clip(0.5 * (start + lower), start + 1, rows - 1)
    # Keep a finite fallback for columns at shed ends and steps.
    unary = np.cumsum(2 * fg - 1, axis=0) - (2 * fg - 1)
    direction = cv2.blur(np.ascontiguousarray(photo_edge), (5, 1))
    unary -= 1.4 * edge + 1.3 * direction
    unary += np.minimum(12, np.maximum(y - d, 0)) * 1.25
    unary[:, ~ok] = 0
    depth = solve(unary, penalty * np.clip(0.17 / scale, 0.55, 1.8))
    return (y >= depth[None, :]) & ok[None, :]


def vector(a):
    """Polygon through pixel edges. Opposed sweeps share the same elbow vertices."""
    if not np.any(a):
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(a.astype("uint8"), connectivity=4)
    if count < 2:
        return None
    a = labels == np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
    # A padded 2x lattice exposes the unit runs without cutting diagonally across an elbow.
    z = cv2.resize(a.astype("uint8"), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    c = max(
        cv2.findContours(z, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea
    )
    pts = c.reshape(-1, 2)
    d = np.roll(pts, -1, axis=0) - pts
    lines = pts[(d[:, 0] == 0) | (d[:, 1] == 0)]
    if len(lines) < 4:
        return None
    prev = np.roll(lines, 1, axis=0)
    nxt = np.roll(lines, -1, axis=0)
    horizontal = abs(nxt[:, 0] - lines[:, 0]) > abs(nxt[:, 1] - lines[:, 1])
    coords = np.where(
        horizontal[:, None],
        np.stack([prev[:, 0], lines[:, 1]], axis=1),
        np.stack([lines[:, 0], prev[:, 1]], axis=1),
    )
    q = Polygon((coords + coords % 2) / 2 - 0.5).simplify(0.01)
    if not q.is_valid or q.is_empty:
        return None
    return q


def fit(fg, edge, grad, g, penalty):
    wing = np.ones_like(fg, dtype=bool)
    for k in range(4):
        valid = profile(np.rot90(fg, k), np.rot90(edge, k), np.rot90(grad[k % 2], k), g, penalty)
        wing &= np.rot90(valid, -k)
    return vector(wing)


def ok(p, q):
    return (
        q is not None
        and q.is_valid
        and q.geom_type == "Polygon"
        and not q.is_empty
        and 0.52 * p.area < q.area < 1.48 * p.area
        and (q & p).area > 0.6 * p.area
    )


def gradients(image):
    arr = image.astype("f")
    # Stabilise brightness without whitening a genuine dark roof.
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype("f")
    values = []
    for k in (0, 1):
        d = np.linalg.norm(np.roll(lab, -1, k) - np.roll(lab, 1, k), axis=-1)
        c = np.linalg.norm(np.roll(arr, -1, k) - np.roll(arr, 1, k), axis=-1)
        values.append(np.minimum(1.0, 0.7 * d / 60.0 + 0.3 * c / 110.0))
    return values


def offset(prior, fg, scale):
    radius = int(np.clip(round(1.8 / scale), 3, 18))
    seed = prior.astype("f")
    score = cv2.matchTemplate(np.pad(fg, radius), seed, cv2.TM_CCORR)
    ys, xs = np.indices(score.shape) - radius
    score -= 0.008 * seed.sum() * (xs**2 + ys**2) * scale**2
    win = np.unravel_index(score.argmax(), score.shape)
    return np.array([xs[win], ys[win]]), float(
        (score[win] - score[radius, radius]) / max(1, seed.sum())
    )


def smooth(a):
    return cv2.GaussianBlur(a.astype("f"), (5, 5), 0.9)


def new_shapes(p, image, prior, meta, field, g):
    r, mat, axes = meta
    inv = cv2.invertAffineTransform(mat)
    scale = g / np.linalg.norm(mat[0, :2])
    fg, top, edge, step, sigma, st = np.moveaxis(field, -1, 0)
    delta, gain = offset(prior, fg, scale)
    displacement = inv[:, :2] @ delta
    grad = gradients(image)
    # In uncertain regions favour the existing roof. In a clear opening use the photograph.
    old = smooth(prior)
    w = np.clip(0.11 + sigma * 1.5, 0.11, 0.68)
    consensus = (1 - w) * fg + w * old
    full = fit(consensus, edge, grad, scale, 8.0)
    roof = fit(np.minimum(fg, top), step, grad, scale, 10.0)
    aligned = cv2.warpAffine(
        field[:, :, :4], np.column_stack([np.eye(2), -delta]), old.shape[::-1]
    )
    aligned_grad = [
        cv2.warpAffine(a, np.column_stack([np.eye(2), -delta]), old.shape[::-1]) for a in grad
    ]
    joint = fit(0.76 * aligned[:, :, 0] + 0.24 * old, aligned[:, :, 2], aligned_grad, scale, 11.0)

    # Keep the fixed map frame as a separate alternative to the native fit.
    def restore(q):
        return m.warp(q, inv) if ok(r, q) and not len(p.interiors) else p

    fixed = restore(joint)
    free = restore(full)
    highest = m.warp(roof, inv) if roof is not None and roof.area > 0.30 * r.area else p
    upper, lower = base.partition(p, highest)
    shapes = dict(registered=translate(p, *displacement), native=free, joint=fixed, top=upper)
    return (
        shapes,
        dict(
            offset=displacement.tolist(), correlation=gain, axes=axes.tolist(), resolution=scale
        ),
        highest,
    )
