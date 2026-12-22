"""Detect an attached surface along one wall using registered height and colour.

All geometry is in source pixels. Directed main edges are counterclockwise.
The addition starts and ends on its anchor. Interior vertices may change
depth, or project beyond an end of the anchor if the roof is wider.
"""

import cv2
import numpy as np
from shapely import Polygon

from .roof_oblique_eaves import samples


def axes(p):
    line = np.asarray(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        line = line[::-1]
    return line


def join(p, edge, q):
    xy = axes(p)
    if not 0 <= edge < len(xy) or p.interiors or not p.is_valid:
        return
    a = np.roll(xy, -edge, axis=0)
    q = np.asarray(q)
    if q.ndim != 2 or q.shape[1] != 2 or len(q) < 4 or not np.isfinite(q).all():
        return
    v = a[1] - a[0]
    s = np.linalg.norm(v)
    if s < 1e-6:
        return
    u = v / s
    x = (q - a[0]) @ u
    y = (q - a[0]) @ (u[::-1] * [1, -1])
    if (
        abs(y[0]) + abs(y[-1]) > 1e-5
        or np.min(y[1:-1]) < -1e-6
        or x[0] < -1e-6
        or x[-1] > s + 1e-6
        or x[-1] <= x[0]
    ):
        return
    part = Polygon(q)
    if not part.is_valid or part.area <= 0:
        return
    outline = np.vstack([a[:1], q, a[1:]])
    poly = Polygon(outline[np.linalg.norm(outline - np.roll(outline, 1, axis=0), axis=1) > 1e-6])
    if (
        not poly.is_valid
        or poly.interiors
        or abs(poly.area - p.area - part.area) > 1e-5
        or p.difference(poly).area > 1e-5
        or part.difference(poly).area > 1e-5
    ):
        return
    return poly


def clearance(p, q, g, near, seams=()):
    """Allow distant party walls only where the proposed side is free."""
    if near is None:
        return "unknown"
    section = Polygon(q)
    if any(section.intersects(line) for line in seams):
        return "seam"
    shared = False
    for other in near:
        if not other.is_valid or other.is_empty:
            return "unknown"
        dist = section.distance(other) * g
        if dist <= 1.25:
            return "close"
        if p.distance(other) * g <= 1.25:
            # A coincident wall has small survey tolerance. Do not extend
            # across a real overlap or beside an ambiguous nearby building.
            if dist < 2.5 or p.intersection(other).area * g * g > 0.5:
                return "ambiguous"
            shared = True
    return "remote" if shared else "clear"


def grid(rgb, g, surface, origin, spacing):
    if (
        surface is None
        or not np.isfinite([g, spacing, *origin]).all()
        or min(g, spacing) <= 0
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or surface.ndim != 2
    ):
        return
    h, w = rgb.shape[:2]
    xy = ((np.dstack(np.meshgrid(np.arange(w), np.arange(h))) + 0.5) * g + origin) / spacing - 0.5
    if xy.min() < 0 or np.max(xy - np.array(surface.shape[::-1]) + 1) > 0:
        return
    z = cv2.remap(surface.astype("f4", copy=False), xy.astype("f4"), None, cv2.INTER_LINEAR)
    if np.isfinite(z).all() and np.ptp(z) <= 100:
        return z


def flood(p, z, g):
    """Find the first substantial, sustained fall on rays out from a high wall.
    Join consecutive supported rays. Keep the two depths when a stepped
    fit explains the rays better than a constant front.
    """
    xy = axes(p)
    offsets = np.arange(-1.5, 14.21, 0.25)
    floor = np.percentile(z, 12)
    for i, a in enumerate(xy):
        wall = xy[(i + 1) % len(xy)] - a
        span = np.linalg.norm(wall) * g
        if span < 1.85 or span > 49:
            continue
        u = wall * g / span
        v = u[::-1] * [1, -1]
        track = np.arange(-3.0, span + 3.0, 0.25)
        pts = a + (track[:, None, None] * u + offsets[None, :, None] * v) / g
        h = samples(z, pts)
        # A height change near the wall is the start of a section, not its far end.
        front = offsets[12:-6]
        inside = h[:, 8:-10]
        drop = (inside - h[:, 16:-2] + h[:, 10:-8] - h[:, 14:-4]) * 0.5
        strong = drop - 0.035 * front
        k = strong.argmax(1)
        idx = np.arange(len(k))
        depth = front[k]
        early = np.median(h[:, 9:12], axis=1)
        mid = h[idx, 6 + (depth * 2).astype(int)]
        above = np.minimum(early, mid) - floor
        active = (
            (above > 1.15)
            & (drop[idx, k] > 1.12)
            & (mid - h[idx, k + 17] > 1.03)
            & (np.abs(early - mid) < 1.6)
        )
        atwall = (track >= 0) & (track <= span)
        backed = np.median(h[:, 1:4], axis=1) - early > 0.48
        active &= (~atwall) | backed
        expanded = cv2.morphologyEx(
            active.astype("uint8")[None], cv2.MORPH_CLOSE, np.ones((1, 4), "uint8")
        )[0]
        ranges = np.flatnonzero(np.diff(np.r_[0, expanded, 0])).reshape(-1, 2)

        def to_xy(coords, a=a, u=u, v=v):
            return a + (np.asarray(coords) @ np.stack([u, v])) / g

        for start, end in ranges:
            use = np.arange(start, end)
            use = use[active[use]]
            if len(use) < 8 or atwall[use].sum() < 6:
                continue
            xs = track[use]
            ds = depth[use]
            left, right = xs[0] - 0.125, xs[-1] + 0.125
            low, high = max(left, 0.0), min(right, span)
            if high - low < 1.7:
                continue
            if low < 0.6:
                low = 0.0
            if span - high < 0.6:
                high = span
            m = np.median(ds)
            if m < 1.5:
                continue
            yield i, to_xy([(low, 0), (low, m), (high, m), (high, 0)]), "height"
            if low - left > 0.8 or right - high > 0.8:
                # A wider section can extend beyond the corner along the wall.
                line = [(low, 0)]
                if low - left > 0.8:
                    line.append((left, 0))
                line.extend([(min(left, low), m), (max(right, high), m)])
                if right - high > 0.8:
                    line.append((right, 0))
                line.append((high, 0))
                yield i, to_xy(line), "wider"
            if len(ds) < 13:
                continue
            split = np.arange(5, len(ds) - 4)
            values = np.cumsum(ds)
            score = values[split - 1] ** 2 / split + (values[-1] - values[split - 1]) ** 2 / (
                len(ds) - split
            )
            k = split[np.argmax(score)]
            d1, d2 = np.median(ds[:k]), np.median(ds[k:])
            b = (xs[k - 1] + xs[k]) * 0.5
            if (
                min(b - low, high - b) < 1.1
                or abs(d1 - d2) < 1
                or min(d1, d2) < 1.45
                or np.abs(ds - np.where(xs < b, d1, d2)).mean() > 0.65
            ):
                continue
            yield i, to_xy([(low, 0), (low, d1), (b, d1), (b, d2), (high, d2), (high, 0)]), "step"


def field(p, rgb, g, z, bank):
    """Pool measurements in metres along the wall, outer edge and both returns."""
    rings = [q for _, q, _ in bank]
    a, d = np.array([(r[0], r[-1]) for r in rings]).transpose(1, 0, 2)
    length = np.linalg.norm(d - a, axis=1)
    u = (d - a) / length[:, None]
    v = u[:, ::-1] * [1, -1]
    left = []
    right = []
    jump = []
    out = []
    for i, (_, q, name) in enumerate(bank):
        x, y = ((q - a[i]) @ np.array([u[i], v[i]]).T).T
        left.append(y[1:].max() if name == "wider" else y[1])
        right.append(y[1:].max() if name == "wider" else y[-2])
        jump.append(x[2] if name == "step" else length[i] * 0.5)
        out.append([x.min(), x.max()])
    left = np.array(left)
    right = np.array(right)
    lo, hi = np.array(out).T
    t = np.linspace(0.07, 0.93, 17)[None, :, None]
    wall = a[:, None] + t * (d - a)[:, None]
    x = lo[:, None] + t[:, :, 0] * (hi - lo)[:, None]
    depth = np.where(x < np.array(jump)[:, None], left[:, None], right[:, None])

    def uv(x, y):
        return a[:, None] + x[:, :, None] * u[:, None] + y[:, :, None] * v[:, None]

    far = uv(x, depth)
    left_rail = a[:, None] + lo[:, None, None] * u[:, None] + t * left[:, None, None] * v[:, None]
    r = a[:, None] + hi[:, None, None] * u[:, None] + t * right[:, None, None] * v[:, None]
    rails = np.stack([wall, far, left_rail, r], axis=1)
    normal = np.stack([v, v, -u, u], axis=1)

    def sample(src, steps):
        pts = (
            rails[:, :, :, None]
            + normal[:, :, None, None] * np.asarray(steps)[None, None, None, :, None] / g
        )
        return samples(src, pts)

    h = sample(z, [-1.45, -1.0, -0.65, -0.3, 0.0, 0.3, 0.65, 1.0, 1.45, 2.5])
    c = sample(rgb, [-0.75, -0.38, -0.16, 0.16, 0.38, 0.75]).astype("f4")
    inner = h[:, :, :, :3].mean(-1)
    outer = h[:, :, :, 6:9].mean(-1)
    diff = inner - outer
    centre = samples(z, uv(x, depth * 0.5))
    core = np.stack([samples(z, uv(x, depth * t)) for t in [0.2, 0.36, 0.5, 0.64, 0.8]], axis=2)
    level = np.median(centre, axis=1)
    gap = np.minimum(inner[:, 0], outer[:, 0]) - h[:, 0, :, 2:7].min(-1)
    grad = np.diff(h, axis=-1)
    colours = c.mean(-1)
    rgb_delta = np.linalg.norm(c[:, :, :, 1] - c[:, :, :, 4], axis=-1)
    contrast = np.abs(colours[:, :, :, 1] - colours[:, :, :, 4]) / (
        colours[:, :, :, 1] + colours[:, :, :, 4] + 15.0
    )
    profile = np.stack(
        [
            np.median(diff, 2),
            (diff > 1.25).mean(2),
            (diff > 0.55).mean(2),
            (diff < -0.5).mean(2),
            np.std(diff, 2),
            np.mean(abs(inner - level[:, None, None]) < 0.8, 2),
            np.mean(abs(outer - level[:, None, None]) < 0.8, 2),
            (level[:, None, None] - outer > 1.3).mean(2),
            (-grad[:, :, :, 2:6].min(-1) > 0.55).mean(2),
            np.mean(contrast, 2),
            np.median(rgb_delta, 2),
            (rgb_delta > 28).mean(2),
            np.median(colours[:, :, :, 1], 2),
            np.std(colours[:, :, :, 1], 2),
            np.abs(colours[:, :, :, 0] - colours[:, :, :, 1]).mean(2),
        ],
        axis=2,
    )
    mask = cv2.fillPoly(np.zeros_like(z, dtype="uint8"), [np.round(axes(p)).astype(np.int32)], 1)
    main = z[cv2.erode(mask, np.ones((11, 11), "u1")) == 1]
    if not len(main):
        return
    low, middle, high = np.percentile(main, [12, 50, 88])
    color = samples(rgb, uv(x, 0.5 * depth)).astype("f4")
    green = (color[:, :, 1] - np.maximum(color[:, :, 0], color[:, :, 2]) > 6).mean(1)
    xy = axes(p)
    span = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)[[i for i, _, _ in bank]]
    size = (hi - lo) * depth.mean(1)
    relative = core - level[:, None, None]
    return np.column_stack(
        [
            profile[:, :2].reshape(len(bank), -1),
            np.sort(profile[:, 2:], axis=1).reshape(len(bank), -1),
            (gap > 0.8).mean(1),
            np.median(gap, 1),
            np.median(abs(relative), axis=(1, 2)),
            np.std(relative, axis=(1, 2)),
            (abs(relative) < 0.5).mean((1, 2)),
            green,
            level - np.percentile(z, 12),
            low - level,
            middle - level,
            high - level,
            np.std(centre, axis=1),
            np.max(abs(np.diff(core, axis=2)), axis=(1, 2)),
            length * g,
            (hi - lo) * g,
            depth.mean(1) * g,
            abs(left - right) * g,
            size * g * g,
            size / p.area,
            length / span,
            span * g,
            (np.abs(diff[:, 0]) < 0.5).mean(1),
            np.median(outer[:, 0], 1) - level,
            (np.abs(centre - level[:, None]) < 0.5).mean(1),
        ]
    )


def candidates(p, rgb, g, z, colour, relief):
    if z is None or p.is_empty or p.interiors or not p.is_valid or len(p.exterior.coords) > 64:
        return []
    items = []
    for i, q, tag in [*colour, *relief, *flood(p, z, g)]:
        ring = np.asarray(q)
        bounds = np.minimum(ring, np.array(rgb.shape[:2][::-1]) - 1 - ring)
        if bounds.min() * g < 1.35:
            continue
        area = cv2.contourArea(ring.astype("f4"))
        if area * g * g < 9.0 or area > p.area * 0.95:
            continue
        if tag not in ("colour", "laser") and join(p, i, ring) is None:
            continue
        items.append((i, ring, tag))
    if not items:
        return []
    features = field(p, rgb, g, z, items)
    if features is None:
        return []
    ret = []
    for (i, q, tag), f in zip(items, features, strict=True):
        if not np.isfinite(f).all():
            continue
        # Hard negatives near rooftops matter. Ignore only rays without
        # any transition at all, or shapes that appear to sit on the ground.
        if f[2] < 0.12 or max(f[17], f[47]) < 0.18:
            continue
        ret.append(dict(edge=int(i), ring=q.tolist(), source=tag, x=f.astype("f4").tolist()))
    return ret
