"""Draw a measured step between two supported back eaves, preserving the primary."""

import numpy as np
from shapely.geometry import Polygon

from .roof_level_support import edge_support, mag, sample
from .roof_missing_wings import unit


def back_step(rgb, lines, g, base, rings, selected, approved):
    """Only the part with its own outer eave can extend to the second depth.

    Require two accepted alternatives at the very same join, one flared end,
    evidence for an outer eave stopping at the shoulder, and a visible short
    return in the original RGB. Never fill a rectangle to the farthest point.
    """
    pts = np.asarray(rings[selected])
    if len(pts) != 5:
        return base, None
    a, b = pts[0], pts[-1]
    u = unit(b - a)
    v = u[::-1] * [1, -1]
    span = mag(b - a) * g
    along = (pts - a) @ u * g
    flip = along.min() < -0.5
    side = -along.min() if flip else along.max() - span
    if side < 1.2:
        return base, None
    inner = (pts - a) @ v * g
    depth = inner.max()
    for i in np.argsort([((np.array(r) - a) @ v).max() for r in rings]):
        if selected == i or not approved[i]:
            continue
        r = np.asarray(rings[i])
        if len(r) != len(pts) or not np.allclose(r[[0, -1]], pts[[0, -1]], rtol=0, atol=1e-5):
            continue
        if np.max(abs((r - pts) @ u)) * g > 0.25:
            continue
        d = ((r - a) @ v).max() * g
        if not 0.60 < d - depth < 2.5:
            continue
        outline = np.array([a, b, b, a]) + np.outer([depth, depth, d, d], v) / g
        far = outline[2:4]
        if edge_support(lines, far, g, tolerance_m=0.3)[0] < 0.75:
            continue
        start = far[1 if flip else 0]
        normal = -u if flip else u
        if edge_support(lines, [start, start + normal * side / g], g, tolerance_m=0.3)[0] > 0.25:
            continue
        along_v = start - np.outer(np.linspace(0.12, 0.88, 11), v) * (d - depth) / g
        grid = along_v[:, None] + np.outer([-0.55, -0.25, 0.55, 0.85], normal) / g
        colour = sample(rgb, grid[None])[0]
        contrast = mag(colour[:, :2].mean(1) - colour[:, 2:].mean(1))
        if np.median(contrast) < 0.12 or np.mean(contrast > 0.08) < 0.75:
            continue
        # Insert the shoulder directly in the selected edge. Avoid a hairline
        # gap caused by unioning two independently rounded polygons.
        path = np.asarray(base.exterior.coords[:-1])
        axis = path - a
        axis = axis @ np.stack([u, v]).T * g
        for j, z in enumerate(axis):
            nxt = axis[(j + 1) % len(axis)]
            if abs(z[1] - depth) > 0.01 or abs(nxt[1] - depth) > 0.01 or nxt[0] - z[0] < span + 0.5:
                continue
            if flip:
                insert = [path[j], outline[0], outline[3], outline[2]]
            else:
                insert = [outline[3], outline[2], outline[1], path[j + 1]]
            result = Polygon(np.vstack([path[:j], insert, path[j + 2 :]]))
            if (
                result.is_valid
                and base.difference(result).area < 1.0e-6
                and abs((result.area - base.area) * g * g - span * (d - depth)) < 0.05
            ):
                return result, dict(
                    extraM2=float(span * (d - depth)),
                    returnM=float(d - depth),
                    onLeft=bool(flip),
                    contrast=float(np.median(contrast)),
                    second=int(i),
                )
    return base, None


def caution(ring, support, size, g, *, scope="footprint", neighbours=(), seams=()):
    """Abstain if the 1.44 m colour strips sample padding or a wall looks stronger.

    This is the visible roof footprint. It must not change a tenancy boundary.
    """
    if scope != "footprint":
        return "protected scope"
    xy = np.asarray(ring)
    margin = np.minimum(xy, np.array(size) - 1 - xy)
    if not np.isfinite(g) or g <= 0 or not np.isfinite(margin).all() or margin.min() * g < 1.44:
        return "widen imagery"
    left, _, right, join = support
    if min(left, right) < 0.50 and join > min(left, right):
        return "stronger existing seam"
    part = Polygon(xy)
    if any(part.intersection(other).area > 1e-6 for other in neighbours):
        return "adjacent building"
    if any(part.intersects(line) for line in seams):
        return "shared boundary"
    return None
