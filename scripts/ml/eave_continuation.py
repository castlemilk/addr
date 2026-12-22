"""Estimate an occluded eave from its opposite side, allowing for an actual setback."""

import numpy as np
from shapely import Polygon

from . import occluded_quadrant as arc
from .eave_bearings import residual, unit


def profiles(p, g):
    v = arc.spans(p)[0]
    if len(v) < 6:
        return
    for q, corners, old, w in arc.openings(v, p, g):
        if not w["span"]:
            continue
        a, b, c, d = corners
        extent = arc.norm(b - a) * g
        depth = arc.norm(c - b) * g
        if extent < 1.75:
            continue
        # Measure the contour perpendicular to the run in the local axes of its opposite.
        along = (d - c) * g / extent
        perp = (b - c) * g / depth
        xy = (v - c) @ np.stack([along, perp], 1) * g
        z = (old - c) @ np.stack([along, perp], 1) * g
        side = z[(z[:, 0] >= -0.2) & (z[:, 0] <= extent + 0.2) & (z[:, 1] < depth * 0.84)]
        if len(side) < 4:
            continue
        vec = np.diff(xy, axis=0, append=xy[:1])
        lengths = arc.norm(vec)
        steps = abs(vec[:, 1])
        mid = xy + vec * 0.5
        # Substantial perpendicular runs in the middle suggest a return, not a cut-off corner.
        internal = (
            (mid[:, 0] > 0.08 * extent) & (mid[:, 0] < extent * 0.92) & (mid[:, 1] < 0.84 * depth)
        )
        upright = abs(vec[:, 0]) < 0.21 * steps
        parallel = abs(vec[:, 0]) > 3 * steps
        weights = np.maximum(0.0, 1 - mid[:, 1] / depth)
        support = parallel & (mid[:, 1] < 0.26)
        strong = steps * internal * upright
        penalty = lengths * internal * weights
        contour = np.diff(side, axis=0)
        axis = arc.norm(contour)
        path = axis.sum()
        if path < 0.8:
            continue
        # A real notch has sharp turns and straight sides. A leaf boundary rarely does.
        cornerscore = abs(contour[:, 0] * contour[:, 1]) / np.maximum(0.0001, axis**2)
        lengths2 = lengths[internal]
        coverage = (
            np.clip(side[:, 0].max(), 0, extent) - np.clip(side[:, 0].min(), 0, extent)
        ) / extent
        offsets = side[:, 1]
        stats = dict(
            departure=max(offsets) / depth,
            along=extent,
            wide=depth,
            fraction=w["fraction"],
            gap=w["depth"],
            cut=w["cut"] / w["add"],
            shape=w["ratio"],
            angle=w["skew"],
            far=w["known"],
            displacement=w["endMove"],
            widthError=w["angleChange"],
            rough=path / (0.01 + arc.norm(side[-1] - side[0])),
            endShort=abs(offsets[0] - offsets[-1]),
            shoulder=min(offsets[0], offsets[-1]),
            depthMean=np.mean(offsets) / depth,
            vertical=strong.max(),
            verticalSum=strong.sum(),
            angular=(cornerscore * axis).sum() / path,
            fitted=(lengths * support).sum() / extent,
            sharp=(penalty * upright).sum() / (0.01 + penalty.sum()),
            visible=(penalty * parallel).sum() / (0.01 + penalty.sum()),
            span=coverage,
            mean=lengths2.mean() if lengths2.size else 0,
            major=lengths2.max() if lengths2.size else 0,
            diagonal=(axis * (cornerscore > 0.2)).sum() / path,
        )
        # Adding the interrupted area is not permission to remove any original vertices.
        new = p.union(q).simplify(0.0001, preserve_topology=True)
        if new.geom_type != "Polygon" or not new.is_valid or len(new.interiors) != len(p.interiors):
            continue
        yield new, {k: round(float(x), 6) for k, x in stats.items()}


def free_ends(p, g, theta):
    """Review only. A pivot along the old return is not the only possible endpoint."""
    v, t, n, d = arc.spans(p)
    for i in range(len(v)):
        j = (i + 1) % len(v)
        if d[i] * g < 2.5 or min(d[i - 1], d[j]) * g < 0.7:
            continue
        a = np.arctan2(*t[i, ::-1])
        err = residual(theta - a)
        if abs(err) > 0.3:
            continue
        coord = np.argmax(np.abs(t[i]))
        for scale in [0.5, 1.0, 1.5]:
            direction = unit(a + err * scale)
            if abs(direction[coord]) < 0.50:
                continue
            span = direction * ((v[j] - v[i])[coord] / direction[coord])
            delta = span - (v[j] - v[i])
            if not 0.18 < arc.norm(delta) * g < 3.5:
                continue
            for f in np.linspace(0, 1, 7):
                z = v.copy()
                z[i] -= delta * f
                z[j] += delta * (1 - f)
                q = Polygon(z, p.interiors)
                if q.is_valid and 0.82 < p.area / q.area < 1.22:
                    yield q
