"""Predict valley creases, edge and interior stops, and the two endpoints of each stroke."""

import numpy as np
from scipy.special import expit

from .direct_valley_inference import VIEWS, session
from .direct_valleys import inputs

GRID = 48
VECTOR_SCALE = 8.0


def fields(chip, weights):
    views = []
    for transpose, fy, fx in VIEWS:
        v = chip.swapaxes(0, 1) if transpose else chip
        views.append(v[:: -1 if fy else 1, :: -1 if fx else 1])
    raw = session(weights).run(["endpoints"], {"roof": inputs(views)})[0]
    for i, (tr, fy, fx) in enumerate(VIEWS):
        v = raw[i, :, :: -1 if fy else 1, :: -1 if fx else 1].copy()
        if fx:
            v[5] *= -1
            v[8] *= -1
        if fy:
            v[6] *= -1
            v[8] *= -1
        if tr:
            v = v.swapaxes(1, 2)
            v[[5, 6]] = v[[6, 5]]
            v[7] *= -1
        raw[i] = v
    out = raw.mean(axis=0)
    out[:5] = expit(out[:5])
    return out


def endpoints(xy, values):
    """Reconstruct both ends; the double-angle vector is invariant to reversing a stroke."""
    center = xy + VECTOR_SCALE * values[:, 5:7]
    half = VECTOR_SCALE * np.linalg.norm(values[:, 7:9], axis=1)
    theta = np.arctan2(values[:, 8], values[:, 7]) / 2
    displacement = half[:, None] * np.stack([np.cos(theta), np.sin(theta)], axis=1)
    return np.stack([center - displacement, center + displacement], axis=1) * 2 + 0.5
