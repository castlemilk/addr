"""Correct the photographed parapet lip and its endpoints using the building frame."""

import numpy as np
from shapely.geometry import LineString

from .roof_local_terraces import predict_head


def axes(p):
    delta = p[:, 1] - p[:, 0]
    length = np.linalg.norm(delta, axis=1)
    u = delta / np.maximum(length[:, None], 1.0e-7)
    flip = u[np.arange(len(u)), abs(u).argmax(1)] < 0
    u[flip] *= -1
    return u, u[:, ::-1] * [-1, 1], np.where(flip[:, None, None], p[:, ::-1], p), length


def features(p, x, outline):
    u, n, q, length = axes(p)
    centre = np.mean(outline, axis=0)
    local = outline[None, :, :] - q[:, :1, :]
    t = (local * u[:, None, :]).sum(2)
    s = (local * n[:, None, :]).sum(2)
    tlo = t.min(1)
    thi = t.max(1)
    slo = s.min(1)
    shi = s.max(1)
    mid = q.mean(1) - centre
    return np.column_stack(
        [
            x,
            u,
            n,
            mid * np.sign(n),
            np.log1p(length),
            np.abs(mid * u).sum(1),
            (mid * n).sum(1),
            tlo,
            thi - length,
            slo,
            shi,
            (thi + tlo - length) / np.maximum(1.0, thi - tlo),
            (shi + slo) / np.maximum(1.0, shi - slo),
        ]
    ).astype(np.float32)


def adjustments(p, x, outline, weights):
    z = features(p, x, outline)
    u, n, q, _ = axes(p)

    def value(key):
        prob = predict_head(z, weights, key).clip(1.0e-7, 1.0 - 1.0e-7)
        return np.log(prob / (1.0 - prob))

    shift = np.clip(value("lateral"), -1.6, 1.6)
    left = np.clip(value("start"), -2.5, 2.5)
    right = np.clip(value("end"), -2.5, 2.5)
    result = (
        q
        + n[:, None, :] * shift[:, None, None]
        + u[:, None, :] * np.stack((left, right), axis=1)[:, :, None]
    )
    return result, predict_head(z, weights, "near")


def inside(p, roof, g):
    shell = roof.buffer(0.0002 / g)
    return np.array([shell.covers(LineString(q / g)) for q in p])
