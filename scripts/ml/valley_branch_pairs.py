"""Pair two photographed seams at their geometric intersection, in ground metres."""

import numpy as np

from .intersecting_pitch_evidence import cross, units


def propose(p, x):
    if not len(p):
        return None
    take = np.flatnonzero((x[:, 1] > 0.84) & (x[:, 4] > 0.38) & (x[:, 0] > 1.65) & (x[:, 0] < 18))
    if len(take) < 2:
        return None
    seg = p[take]
    u = units(seg[:, 1] - seg[:, 0])
    a, b = np.where(np.triu(abs(u @ u.T) < 0.27, k=1))
    if not len(a):
        return None
    # Intersect the actual support lines, not a midpoint that changes their slope.
    t = cross(seg[b, 0] - seg[a, 0], u[b]) / cross(u[a], u[b])
    centre = seg[a, 0] + t[:, None] * u[a]
    ij = take[np.column_stack([a, b])]
    dist = np.linalg.norm(centre[:, None, None, :] - p[ij], axis=3)
    gap = dist.min(2)
    size = dist.max(2)
    allowed = (gap <= np.minimum(0.37 * x[ij, 0], 1.9)) & (size >= 1.6)
    keep = allowed.all(1)
    if not keep.any():
        return None
    ij = ij[keep]
    centre = centre[keep]
    gap = gap[keep]
    size = size[keep]
    far = p[ij, dist[keep].argmax(2)]
    lines = np.stack((np.broadcast_to(centre[:, None, :], far.shape), far), 2)
    vec = units(far - centre[:, None])
    dot = abs((vec[:, 0] * vec[:, 1]).sum(1))
    obs = x[ij]
    z = np.column_stack(
        [
            dot,
            gap.min(1),
            gap.max(1),
            size.min(1),
            size.max(1),
            size.min(1) / size.max(1),
            (gap / size).max(1),
            obs.min(1),
            obs.max(1),
        ]
    )
    return ij, lines, z.astype("f4")
