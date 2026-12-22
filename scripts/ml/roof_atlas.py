"""Conservative straight-run experiment and length scores in native photo coordinates."""

from math import isfinite

import numpy as np
from shapely import Polygon


def straight_runs(roof, g, limit=0.18):
    """Prune weak vertices only; each proposed chord stays near the *original* ring."""
    if not isfinite(g) or g <= 0 or limit <= 0:
        raise ValueError("Invalid scale")
    if roof.is_empty or not roof.is_valid or roof.interiors:
        return roof
    q = roof
    while len(q.exterior.coords) > 5:
        x = np.asarray(q.exterior.coords[:-1])
        a = x - np.roll(x, 1, axis=0)
        b = np.roll(x, -1, axis=0) - x
        cross = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        width = np.linalg.norm(a + b, axis=1)
        eps = 1e-9
        error = g * cross / np.maximum(width, eps)
        remove = (error <= limit) & (np.sum(a * b, axis=1) > 0)
        for i in np.argsort(error):
            if not remove[i]:
                continue
            trial = Polygon(np.delete(x, i, axis=0))
            if (
                trial.is_valid
                and trial.boundary.hausdorff_distance(roof.boundary) * g <= limit
                and trial.symmetric_difference(roof).area <= 0.03 * roof.area
            ):
                q = trial
                break
        else:
            break
    return q


def covered(proposal, reference, g, tolerance=0.35):
    """Fraction of marked perimeter within tolerance, including courtyards."""
    if (
        not isfinite(g)
        or g <= 0
        or tolerance <= 0
        or reference.is_empty
        or not reference.is_valid
        or reference.length <= 0
    ):
        raise ValueError("Invalid scale or target")
    if proposal.is_empty:
        return 0.0
    return min(
        1.0,
        reference.boundary.intersection(proposal.boundary.buffer(tolerance / g)).length
        / reference.length,
    )
