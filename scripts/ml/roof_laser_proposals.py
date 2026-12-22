"""Propose lower surfaces independently from the laser grid. Review only."""

import cv2
import numpy as np
from shapely import Polygon

from . import roof_lower_sections as scan
from .roof_lower_selection import draw
from .roof_oblique_eaves import samples


def relief_features(z, rings, g):
    a, b, c, d = np.asarray(rings).transpose(1, 0, 2)
    start = np.stack([a, b, a, d], axis=1)
    end = np.stack([d, c, b, c], axis=1)
    normal = np.stack([a - b, b - a, a - d, d - a], axis=1)
    span = np.linalg.norm(normal, axis=-1)
    t = np.linspace(0.12, 0.88, 15)[None, None, :, None]
    rails = start[:, :, None, :] + t * (end - start)[:, :, None, :]
    offset = np.array([-1.0, -0.65, -0.32, 0.0, 0.32, 0.65, 1.0, 1.5, 2.0])
    radius = np.maximum(offset, -0.63 * g * span[..., None])
    pts = (
        rails[:, :, :, None, :]
        + (normal / (g * span[..., None]))[:, :, None, None, :] * radius[:, :, None, :, None]
    )
    h = samples(z, pts)
    inner = h[:, :, :, :2].mean(-1)
    outer = h[:, :, :, 6:8].mean(-1)
    delta = inner - outer
    delta[:, 0] *= -1
    core = samples(
        z,
        a[:, None, None, :]
        + np.linspace(0.15, 0.85, 9)[None, :, None, None] * (b - a)[:, None, None, :]
        + np.linspace(0.12, 0.88, 11)[None, None, :, None] * (d - a)[:, None, None, :],
    )
    centre = np.median(core, axis=(1, 2))
    flat = np.abs(core - centre[:, None, None])
    gap = np.minimum(inner[:, 0], outer[:, 0]) - h[:, 0, :, 2:6].min(-1)
    profiles = np.stack(
        [
            np.median(delta, axis=-1),
            np.mean(delta > 1.0, axis=-1),
            np.std(delta, axis=-1),
            np.mean(np.abs(inner - centre[:, None, None]) < 0.75, axis=-1),
            np.mean((centre[:, None, None] - outer) > 1.2, axis=-1),
            np.median(np.max(np.abs(np.diff(h[:, :, :, 1:7], axis=-1)), axis=-1), axis=-1),
        ],
        axis=-1,
    )
    return np.column_stack(
        [
            profiles[:, :2].reshape(len(a), -1),
            np.sort(profiles[:, 2:], axis=1).reshape(len(a), -1),
            (gap > 0.7).mean(1),
            (gap > 1.25).mean(1),
            np.median(gap, axis=1),
            np.median(flat, axis=(1, 2)),
            (flat < 0.65).mean((1, 2)),
            np.std(core, axis=(1, 2)),
        ]
    )


def proposals(p, shape, g, surface, origin, spacing=0.5):
    """The scan expects a 3-channel field. Encode 2 m of relief as a full edge response."""
    if surface is None or not np.isfinite([g, spacing, *origin]).all() or min(g, spacing) <= 0:
        return []
    x, y = shape[1], shape[0]
    coords = (np.dstack(np.meshgrid(np.arange(x), np.arange(y))) + 0.5) * g + origin
    coords = coords / spacing - 0.5
    if coords.min() < 0 or np.max(coords - (np.asarray(surface.shape[::-1]) - 1)) > 0:
        return []
    z = cv2.remap(surface, coords.astype("f4"), None, cv2.INTER_LINEAR)
    if not np.isfinite(z).all() or np.ptp(z) > 100:
        return []
    field = np.repeat(((z - z.min()) * (85 / (np.sqrt(3) * 2))).astype("f4")[:, :, None], 3, axis=2)
    result = scan.offers(p, field, g, np.empty((0, 2, 2)))
    if not result:
        return []
    feats = relief_features(z, [q for _, q, _ in result], g)
    rows = []
    for (i, q, desc), f in zip(result, feats, strict=True):
        if np.isfinite(f).all() and draw(p, i, q) is not None:
            rows.append(
                dict(
                    edge=i,
                    ring=q.tolist(),
                    x=np.r_[desc, desc[1] * desc[2] / (p.area * g * g), f].tolist(),
                )
            )
    return rows


def safe(p, row, g, near, seams=()):
    """Do not grant attachment permission even to an isolated alternative."""
    q = Polygon(row["ring"])
    return (
        near is not None
        and all(min(p.distance(a), q.distance(a)) * g > 1.25 for a in near)
        and not any(q.intersects(s) for s in seams)
        and draw(p, row["edge"], row["ring"]) is not None
    )
