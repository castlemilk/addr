"""Resolve only kinks introduced by the new corner. Do not square off remote edges."""

import numpy as np
from shapely import Polygon

from .roof_connected_route import hazard
from .roof_connected_spans import envelope


def tie(p, q, g, axes, frame=None, others=()):
    rect = envelope(p, q, g, axes, frame, others)
    if q.equals(rect):
        return q
    a = np.asarray(q.exterior.coords[:-1])
    old = np.asarray(p.exterior.coords[:-1])
    new = np.flatnonzero(np.linalg.norm(a[:, None] - old[None, :], axis=-1).min(axis=1) > 1.0e-5)
    if len(new) != 1 or len(a) < 6:
        return q
    # A short, angled remnant of the old mask can create a second corner at the new junction.
    # Operate on the one ray with that remnant. All other points must remain fixed.
    fitted = np.asarray(rect.exterior.coords[:-1])
    attempts = []
    for step in (1, -1):
        v = np.roll(a, -int(new[0]), axis=0)[(step * np.arange(len(a))) % len(a)]
        leg = v[1] - v[0]
        arm = v[2] - v[1]
        short, long = np.linalg.norm(leg), np.linalg.norm(arm)
        if short < 1.0e-5 or short > 3 or short * 5 > long or long * g < 2.0:
            continue
        if not 0 < leg @ arm < np.cos(np.radians(20)) * short * long:
            continue
        # No independent reduction of a clean eave. Use a projected endpoint only if the
        # measured opposite run extends to it and it agrees with the current pixel column.
        end = fitted[np.argmin(np.linalg.norm(fitted - v[2], axis=1))]
        if np.linalg.norm(end - v[2]) > 1.5 or np.linalg.norm(end - v[0]) < long:
            continue
        read = v[3] - v[2]
        if abs(read @ arm) > 0.12 * np.linalg.norm(read) * long:
            continue
        trial = Polygon(np.vstack([v[0], end, v[3:]]))
        if hazard(p, trial, g, frame, others) or (q - trial).area * g * g > 0.001:
            continue
        if (trial - q).area > (q - p).area * 2:
            continue
        attempts.append(trial)
    return attempts[0] if len(attempts) == 1 else q
