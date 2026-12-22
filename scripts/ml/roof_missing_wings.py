"""Retrieve and score outward eave completions. Geometry uses original image pixels."""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely.geometry import Polygon


@dataclass
class Patch:
    kind: str
    points: np.ndarray
    ring: np.ndarray


def unit(x):
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))


def proposals(rgb, roof, g, *, corners_only=False):
    """Existing holes and ambiguous disconnected regions are never filled."""
    if roof.is_empty or not roof.is_valid or roof.interiors:
        return []
    p = np.array(roof.exterior.coords[:-1])
    if not roof.exterior.is_ccw:
        p = p[::-1]
    h, w = rgb.shape[:2]
    options = []

    def add(kind, pts, ring):
        z = np.asarray(pts)
        if np.min(z) < 1 or (z >= np.array([w, h]) - 1).any():
            return
        delta = Polygon(z)
        if not delta.is_valid or not 0.7 <= delta.area * g * g <= min(64, roof.area * g * g * 0.42):
            return
        shape = Polygon(ring)
        if not shape.is_valid or abs(shape.area - roof.area - delta.area) > 1e-4:
            return
        if delta.intersection(roof).area > 1e-5:
            return
        options.append(Patch(kind, z, np.array(ring)))

    for i in range(len(p)):
        q = np.roll(p, -i, axis=0)
        a = q[0]
        for k in (2, 3):
            if len(q) < k + 3:
                continue
            b = q[k - 1]
            axes = np.array([a - q[-1], b - q[k]])
            if g * np.linalg.norm(axes, axis=1).min() < 0.85:
                continue
            u, v = unit(axes)
            if abs(u @ v) > 0.24:
                continue
            length = np.linalg.solve(np.stack((u, -v), axis=1), b - a)
            if min(length) * g < 0.55 or max(length) * g > 9.0:
                continue
            tip = a + length[0] * u
            if k == 3 and np.linalg.norm(q[1] - (a + b - tip)) * g > min(length) * g * 0.34 + 0.21:
                continue
            add("corner", [a, tip, b, *q[1 : k - 1]], np.vstack([tip, q[k:]]))

        if corners_only:
            continue

        # Look outward from this eave for a parallel edge with two perpendicular returns.
        u = unit(q[1] - a)
        v = np.array([u[1], -u[0]])
        width = np.linalg.norm(q[1] - a)
        n = int(round(width))
        if width * g < 3 or n > 1000:
            continue
        depth = round(6 / g)
        xy = (
            a
            + np.linspace(-2, width + 2, n + 5)[:, None] * u
            + np.arange(-2, depth + 3)[:, None, None] * v
        )
        im = cv2.remap(
            rgb, xy.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ).astype(np.float32)
        dx = np.minimum(1, np.linalg.norm(im[2:-2, 4:] - im[2:-2, :-4], axis=2) / 90)
        dy = np.minimum(1, np.linalg.norm(im[4:, 2:-2] - im[:-4, 2:-2], axis=2) / 90)
        y = np.arange(depth + 1)
        by_col = np.cumsum(dx, axis=0) / (y[:, None] + 1)
        side = by_col + 0.1 * dy
        side[:, [0, -1]] = np.maximum(side[:, [0, -1]], 0.45)
        width_min = round(1.65 / g)
        # Pairs of visible uprights plus the original endpoints bound each search.
        top = np.argpartition(side, -min(6, n + 1), axis=1)[:, -6:]
        ends = np.broadcast_to([0, n], (depth + 1, 2))
        top = np.concatenate([top, ends], axis=1)
        a0, b0 = np.triu_indices(top.shape[1], 1)
        left = np.minimum(top[:, a0], top[:, b0])
        right = np.maximum(top[:, a0], top[:, b0])
        extent = np.maximum(1, right - left)
        yy = y[:, None]
        pref = np.cumsum(dy, axis=1)
        outer = (pref[yy, right] - pref[yy, left]) / extent
        join = (pref[0, right] - pref[0, left]) / extent
        uprights = np.minimum(side[yy, left], side[yy, right])
        quality = outer + 0.55 * uprights - 0.7 * join
        valid = (
            (extent >= width_min)
            & (extent * g < 15)
            & (yy * g >= 0.65)
            & (uprights > 0.19)
            & (outer > 0.24)
            & (quality > 0.38)
            & (extent * yy * g * g <= 64)
        )
        if not valid.any():
            continue
        order = np.flatnonzero(valid)
        chosen = []
        for idx in order[np.argsort(-quality.ravel()[order])[:45]]:
            start_col, r, d = int(left.flat[idx]), int(right.flat[idx]), idx // left.shape[1]
            if start_col * g < 0.46:
                start_col = 0
            if (n - r) * g < 0.46:
                r = n
            if any(abs(start_col - s) + abs(r - t) + abs(d - h0) < 0.8 / g for s, t, h0 in chosen):
                continue
            chosen.append((start_col, r, d))
            s = a + u * (width * start_col / n) if start_col else a
            t = a + u * (width * r / n) if r < n else q[1]
            patch = [s, s + d * v, t + d * v, t]
            ring = np.vstack([*([a] if start_col else []), *patch, q[1 if r < n else 2 :]])
            add("wing", patch, ring)
            if len(chosen) >= 3:
                break
    return options


def features(rgb, g, patches):
    """Compare colour, vegetation, texture and boundary persistence at each side.

    A missing corner has two new borders and one or two old seams. A wing
    has three new borders. Neither a tree nor panel contrast alone is an eave.
    """
    if not patches:
        raise ValueError("Empty patch batch")
    x = np.stack(
        [np.vstack([p.points, p.points[-1]]) if len(p.points) == 3 else p.points for p in patches]
    )
    wings = np.array([p.kind == "wing" for p in patches])
    d = np.roll(x, -1, axis=1) - x
    n = unit(d[:, :, [1, 0]] * [-1, 1])
    centres = x.mean(1)
    n *= np.sign(np.sum(n * (centres[:, None] - x), axis=-1, keepdims=True))
    pts = x[:, :, None] + np.linspace(0.11, 0.89, 15)[None, None, :, None] * d[:, :, None]
    # y, x are already in image space. Sample both sides at increasing distances.
    locations = (
        pts[:, :, :, None]
        + (np.array([-0.61, -0.25, -0.11, 0.11, 0.25, 0.61]) / g)[:, None] * n[:, :, None, None]
    )
    valid = (locations >= 0).all(-1) & (locations < np.array(rgb.shape[1::-1]) - 1).all(-1)
    colors = cv2.remap(
        rgb,
        locations.reshape(-1, 90, 2).astype(np.float32),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    z = colors.reshape(*locations.shape[:-1], 3).astype(np.float32) / 255.0
    stats = []

    def summarize(y):
        stats.extend(
            [y.mean(2), y.std(2), np.sort(y, axis=2)[:, :, 3], np.sort(y, axis=2)[:, :, 11]]
        )

    def norm(a):
        return np.linalg.norm(a, axis=-1)

    summarize(valid.mean(3))
    for k in (0, 1, 2):
        outer = z[:, :, :, k]
        inner = z[:, :, :, -k - 1]
        diff = inner - outer
        mag = norm(diff)
        summarize(mag)
        summarize(norm(diff - diff.mean(-1, keepdims=True)))
        summarize(diff.mean(-1))
        stats.append((mag > 0.14).mean(2))
    for layer in (z[:, :, :, 0], z[:, :, :, -1]):
        summarize(layer.mean(-1))
        green = 2 * layer[:, :, :, 1] - layer[:, :, :, 0] - layer[:, :, :, 2]
        summarize(green)
        stats.append((green > 0.09).mean(2))
        stats.append(norm(np.diff(layer, axis=2)).mean(2))
    f = np.stack(stats, axis=2)
    tri = np.array([len(p.points) == 3 for p in patches])
    f[tri, 2] = f[tri, 3]
    lengths = np.linalg.norm(d, axis=2) * g
    exterior = np.where(wings[:, None, None], f[:, 2:3], f[:, :1])
    rim = np.concatenate([f[:, :2], exterior], axis=1)
    seam = np.stack([np.where(wings[:, None], f[:, 3], f[:, 2]), f[:, 3]], axis=1)
    return np.column_stack(
        [
            wings,
            tri,
            np.minimum(lengths[:, 0], lengths[:, 1]),
            np.maximum(lengths[:, 0], lengths[:, 1]),
            rim.mean(1),
            rim.min(1),
            rim.max(1),
            seam.mean(1),
            seam.max(1),
            rim.mean(1) - seam.mean(1),
        ]
    ).astype(np.float32)


def select(scores, types, floors):
    """Allow at most one change per original outline. No successive growth."""
    if not len(scores):
        return None
    thresholds = np.asarray(floors)[np.asarray(types, dtype=int) - 1]
    margin = (np.asarray(scores) - thresholds) / np.maximum(1e-9, 1 - thresholds)
    i = int(margin.argmax())
    return i if margin[i] > 0 else None


def predict(rgb, roof, g, weights):
    from scipy.special import expit

    from .roof_interior_valleys import logits

    options = proposals(rgb, roof, g)
    if not options:
        return [], [], None
    matrix = design(rgb, g, options) if "extended" in weights else features(rgb, g, options)
    scores = expit(logits(matrix, weights))
    winner = select(
        scores, [1 if opt.kind == "corner" else 2 for opt in options], weights["floors"]
    )
    return options, scores.tolist(), winner


def context_features(rgb, g, patches):
    """Check for roof material on both sides of the old seam and beyond the new rim."""
    # Measure each side separately so a panel or a long shadow on a single
    # edge cannot stand in for two returns and a credible outer eave.
    x = np.stack(
        [np.vstack([p.points, p.points[-1]]) if len(p.points) == 3 else p.points for p in patches]
    )
    wing = np.array([p.kind == "wing" for p in patches])
    d = np.roll(x, -1, axis=1) - x
    n = unit(d[:, :, [1, 0]] * [-1, 1])
    n *= np.sign(np.sum(n * (x.mean(1)[:, None] - x), axis=-1, keepdims=True))
    lengths = np.linalg.norm(d, axis=2) * g
    pts = x[:, :, None] + np.linspace(0.09, 0.91, 13)[None, None, :, None] * d[:, :, None]
    dist = np.array([-1.1, -0.75, -0.46, -0.28, -0.12, 0.12, 0.28, 0.46, 0.75, 1.1])
    loc = pts[:, :, :, None] + (dist / g)[:, None] * n[:, :, None, None]
    z = cv2.remap(
        rgb,
        loc.reshape(-1, 130, 2).astype(np.float32),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    z = z.reshape(*loc.shape[:-1], 3).astype(np.float32) / 255.0
    left = z[:, :, :, :5]
    right = z[:, :, :, 5:]
    jump = np.linalg.norm(left - right[:, :, :, ::-1], axis=-1)
    # Persistent outward transition, continuity through a possible hidden join,
    # and differences between the two returns.
    stats = [jump.mean(2), jump.std(2), np.linalg.norm(np.diff(z, axis=3), axis=-1).mean(2)]
    for layer in [left, right]:
        stats.extend(
            [
                layer.mean((2, 3)),
                layer.std((2, 3)),
                np.linalg.norm(np.diff(layer, axis=2), axis=-1).mean(2),
            ]
        )
    f = np.dstack(stats)
    first, far, third, seam = f.transpose(1, 0, 2)
    tip = np.where(wing[:, None], far, (first + far) / 2)
    other = np.where(wing[:, None], third, far)
    # Distance to the side of the image and old edge lengths are deliberately
    # absent. They reveal too much about how a surveyed chip was cropped.
    return np.column_stack(
        (lengths[:, :2], tip, abs(first - other), tip - seam, (first + other) / 2 - seam)
    ).astype(np.float32)


def design(rgb, g, patches):
    return np.column_stack([features(rgb, g, patches), context_features(rgb, g, patches)])
