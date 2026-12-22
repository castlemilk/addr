"""Describe how both roof planes fall around a supplied crease, using the original aerial only."""

import numpy as np
from shapely.geometry import Point
from shapely.geometry.polygon import orient

from . import roof_wing_axes as wings


def features(im, roof, g, lines):
    if not lines:
        return np.empty((0, 0), np.float32)
    photo = wings.Photo(im, roof, g)
    segments = np.asarray(lines, dtype=float)
    profile = photo.profiles(segments * g)
    ring = np.asarray(orient(roof.simplify(0.35 / g), sign=1).exterior.coords[:-1])
    dirs = np.roll(ring, -1, axis=0) - ring
    direction = dirs / np.maximum(1e-8, np.linalg.norm(dirs, axis=1)[:, None])
    prev = np.roll(direction, 1, axis=0)
    inside = ring[(prev[:, 0] * direction[:, 1] - prev[:, 1] * direction[:, 0]) < -0.38]
    out = []
    for i, p in enumerate(segments):
        u = wings.unit(p[1] - p[0])
        normal = np.array([-u[1], u[0]])
        stations = p[0] + np.linspace(0.12, 0.88, 13)[:, None] * (p[1] - p[0])
        eave = [roof.boundary.distance(Point(point)) * g for point in p]
        returns = (
            [np.linalg.norm(inside - point, axis=1).min() * g for point in p]
            if len(inside)
            else [25.0, 25.0]
        )
        mid = photo.field.at(2, stations)
        cross = []
        for distance in (0.55, 1.15, 2.25):
            left = photo.field.at(2, stations + normal * distance / g) - mid
            right = photo.field.at(2, stations - normal * distance / g) - mid
            # A trough is below both flanks; a true crest rises above both.
            cross.extend(
                [
                    np.median(np.minimum(left, right)),
                    np.median(np.maximum(left, right)),
                    np.mean((left > 0) & (right > 0)),
                    np.mean((left < 0) & (right < 0)),
                ]
            )
        x = wings.parent.trial.evidence(p, photo.field, g, [])
        out.append(np.r_[x[:6], x[9:], profile[i], sorted(eave), sorted(returns), cross])
    return np.asarray(out, np.float32)
