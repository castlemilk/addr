"""Physical support from a co-registered surface. All distances are metres."""

import numpy as np
from scipy.ndimage import map_coordinates
from shapely import contains_xy


def relief(z, p, ring, g, origin=(0.0, 0.0), spacing=0.5):
    """Origin is the upper left image *edge* in surface grid metres. Ignore missing pixels."""
    q = np.asarray(ring, dtype=float)
    if q.shape != (4, 2) or not np.isfinite(q).all() or spacing <= 0 or g <= 0:
        return None
    a, b, c, d = (q + 0.5) * g + origin
    span = np.linalg.norm(d - a)
    depth = np.linalg.norm(b - a)
    if min(span, depth) < 1:
        return None
    u = (d - a) / span
    v = (b - a) / depth
    if abs(u @ v) > 0.01:
        return None
    if np.linalg.norm(b + d - a - c) > 0.1:
        return None
    t = np.linspace(0.10, 0.90, 19)
    # On each edge take strips that stay within narrow additions.
    ends = np.array([a, b, a, d])
    line = np.array([d - a, c - b, b - a, c - d])
    normal = np.array([v, -v, u, -u])
    width = np.array([depth, depth, span, span])
    off = np.array([-2.25, -1.5, -1, -0.5, 0, 0.5, 0.9, 1.3, 1.7])
    distances = np.minimum(off[None, :], width[:, None] * 0.65)
    pts = (
        ends[:, None, None, :]
        + t[None, None, :, None] * line[:, None, None, :]
        + distances[:, :, None, None] * normal[:, None, None, :]
    )
    inside = a + np.linspace(0.15, 0.85, 9)[:, None, None] * (b - a) + t[None, :, None] * (d - a)
    query = np.vstack((pts.reshape(-1, 2), inside.reshape(-1, 2))) / spacing - 0.5
    h = map_coordinates(z, query[:, ::-1].T, order=1, cval=np.nan, output=np.float64)
    if not np.isfinite(h).all() or np.ptp(h) > 100:
        return None
    walls = h[: -inside.size // 2].reshape(pts.shape[:3])
    h = h[-inside.size // 2 :].reshape(inside.shape[:2])
    outer = walls[:, :3].mean(axis=1)
    inner = walls[:, 6:].mean(axis=1)
    delta = (inner - outer).clip(-8, 8)
    drop = delta[1:]
    seam = -delta[0]
    # A trough across the shared edge is evidence of a gap between two buildings.
    gap = np.minimum(outer[0], inner[0]) - walls[0, 2:7].min(axis=0)
    elevated = (drop > 1.35).mean(1)
    middles = np.median(drop, axis=1)
    level = inner[0] - inner[1]
    grad = np.diff(walls[1:], axis=1)
    clarity = (grad[:, 2:6].max(1) > 0.55).mean(1)
    f = [
        *np.sort(elevated),
        elevated[0],
        elevated.mean(),
        *np.sort(middles),
        middles[0],
        middles.mean(),
        *np.sort(clarity),
        clarity[0],
        clarity.mean(),
        np.median(seam),
        np.mean(seam > 0.8),
        np.mean(seam < -0.6),
        np.mean(gap > 0.65),
        np.mean(gap > 1.25),
        np.median(gap),
        np.median(level),
        np.median(np.abs(level)),
        np.median(h) - np.percentile(outer[1:], 15),
        np.std(h),
        np.percentile(h, 90) - np.percentile(h, 10),
        np.std(np.diff(h, axis=0)),
        np.std(np.diff(h, axis=1)),
        np.mean(np.abs(np.diff(h, axis=0)) > 0.6),
        np.mean(np.abs(np.diff(h, axis=1)) > 0.6),
        np.mean((inner[0] - outer[1]) > 1.5),
        np.mean(np.min(walls[0], axis=0) - outer[1] > 1.25),
        np.mean(np.max(walls[0, 2:7], axis=0) - inner[0] > 0.75),
        np.mean(np.abs(seam) < 0.45),
        np.mean(np.abs(drop) < 0.6),
        np.mean(np.abs(grad[:, 3:5]).max(1) > 0.55),
    ]
    # Independent pitch and separation checks using only the seed outline.
    bounds = np.array(p.bounds).reshape(2, 2)
    xy = (bounds + 0.5) * g + origin
    step = np.linspace(0.05, 0.95, 18)
    x, y = np.meshgrid(*(xy[0, :, None] + step * (xy[1] - xy[0])[:, None]))
    keep = contains_xy(p.buffer(-0.7 / g), (x - origin[0]) / g - 0.5, (y - origin[1]) / g - 0.5)
    if keep.sum() < 12:
        return None
    main = map_coordinates(
        z, np.array([y[keep], x[keep]]) / spacing - 0.5, order=1, cval=np.nan, output=np.float64
    )
    if not np.isfinite(main).all() or np.max(np.abs(main - np.median(h))) > 100:
        return None
    eave, base, crest = np.percentile(main, [10, 50, 90])
    m, r = np.percentile(h, [50, 90])
    # Compare a step against the lowest side of the whole seed, not just the tall end.
    f.extend(
        [
            crest - eave,
            eave - r,
            base - m,
            crest - m,
            (main < r + 0.5).mean(),
            (h >= eave - 0.75).mean(),
            (np.abs(main - base) < 0.2).mean(),
            (np.abs(h - m) < 0.20).mean(),
            (np.abs(h - m) < 0.50).mean(),
            np.median(outer[0]) - eave,
            np.median(inner[0]) - m,
            np.mean(np.abs(outer[1] - m) < 1.0),
            np.mean((walls[1, 2] - m) < -1.25),
            np.mean((walls[1, 6] - m) > -0.75),
            np.mean((walls[0, 5] - m) < -1.25),
            np.mean(
                (np.abs(walls[0, 6] - m) < 0.55) & (outer[0] - m > 1.1) & (m - outer[1] > 1.15)
            ),
        ]
    )
    return np.asarray(f, dtype="f4")
