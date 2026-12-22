"""Extend two eaves only when the camera cut through them and the photo supports a continuation."""

import cv2
import numpy as np
from shapely import Polygon

from .roof_extent_repairs import length, mask


def unit(v):
    return v / max(length(v), 1e-9)


def ends(p, frame, g):
    a = np.asarray(p.exterior.coords)[:-1]
    f = np.array(frame.exterior.coords)
    # Project to the normal of each camera side. Ignore a single point of contact.
    for u, v in zip(f[:-1], f[1:], strict=True):
        t = unit(v - u)
        near = abs((a - u) @ [-t[1], t[0]]) <= 1.15
        for i in np.flatnonzero(near & ~np.roll(near, 1)):
            j = i
            while near[(j + 1) % len(a)]:
                j = (j + 1) % len(a)
            if j == i or length(a[j] - a[i]) * g < 0.8:
                continue

            def rail(idx, step):
                k = (idx + step) % len(a)
                for _ in range(len(a) - 3):
                    if length(a[idx] - a[k]) * g >= 1.35:
                        break
                    k = (k + step) % len(a)
                return unit(a[idx] - a[k])

            yield a[i], a[j], rail(i, -1), rail(j, 1)


def sample(arr, xy):
    return cv2.remap(arr, xy.astype("f4"), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def end_wall(a, b, u, v, rgb, prob, g):
    # Measure the cross-slope colour break at successive wall positions.
    d = unit(u + v)
    if (b - a) @ d < 0:
        a, b = b, a
    delta = (b - a) @ d
    if delta * g > 7:
        return None
    base = a + d * delta
    if length(base - b) * g < 1.5:
        return None
    points = base + (b - base) * np.linspace(0.1, 0.9, 25)[:, None]
    s = np.arange(-6, 9 / g, 1.0)
    xy = points[None, :, :] + s[:, None, None] * d
    image = sample(rgb, xy).astype("f4")
    profile = sample(prob, xy).mean(1)
    if profile[7:10].mean() < 0.76:
        return None
    below = np.flatnonzero(profile[6:] < 0.48)
    if not len(below) or below[0] < 3:
        return None
    expected = below[0] + 6
    # Reward an edge present over the width, not a single high contrast pixel.
    contrast = length(image[4:] - image[:-4])
    signal = np.median(contrast, 1) + 0.6 * np.percentile(contrast, 25, axis=1)
    vote = np.maximum(0, profile[:-4] - profile[4:])
    ix = np.arange(2, len(s) - 2)
    scores = (signal + 30 * vote) * np.exp(-0.5 * ((ix - expected) * g / 0.75) ** 2)
    scores[ix < 9] = 0
    j = int(ix[np.argmax(scores)])
    if scores.max() < 28 or profile[6:j].mean() < 0.76:
        return None
    return Polygon([a, b, b + s[j] * d, base + s[j] * d])


def complete(p, frame, rgb, g, field):
    q = p
    actions = []
    prob = field[:, :, 0]
    for a, b, u, v in ends(p, frame, g):
        dot = u @ v
        if abs(dot) < 0.27:
            k, m = np.linalg.solve(np.stack((u, -v), axis=1), b - a)
            if min(k, m) * g < 0.18 or max(k, m) * g > 14:
                continue
            patch = Polygon([a, b, a + u * k])
            kind = "corner"
        elif dot > 0.977:
            patch = end_wall(a, b, u, v, rgb, prob, g)
            kind = "cap"
        else:
            continue
        if (
            patch is None
            or not patch.is_valid
            or patch.area > 0.8 * p.area
            or patch.area * g * g < 0.40
        ):
            continue
        if patch.intersection(frame).area > 0.17 * patch.area:
            continue
        pixels = mask(patch, prob.shape) > 0
        if pixels.sum() < 6 or pixels.sum() < 0.80 * patch.area:
            continue
        support = float(prob[pixels].mean())
        if support < (0.64 if kind == "corner" else 0.73):
            continue
        enlarged = q.union(patch)
        if (
            enlarged.geom_type != "Polygon"
            or not enlarged.is_valid
            or len(enlarged.interiors) != len(q.interiors)
        ):
            continue
        if enlarged.area > 1.85 * p.area:
            continue
        q = enlarged
        actions.append([kind, round(support, 4)])
    if actions:
        q = q.simplify(0.04)
    return q, actions
