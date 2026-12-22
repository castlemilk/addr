"""Follow a lower roof along its own eave, including the portion beyond a wall step.

Geometry is measured in metres in each wall's frame. Only the lower roof is
extended. An internal corner on the taller roof is retained as a join.
"""

import numpy as np
from shapely import Polygon

from . import roof_wall_profile as profile
from . import roof_wall_sections as wall
from .roof_oblique_eaves import samples


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)


def trace(p, g, z):
    """Detect two successive falls, tracking the second independently of the first."""
    xy = wall.axes(p)
    offsets = np.arange(-1.0, 14.01, 0.25)
    for i, a in enumerate(xy):
        w = xy[(i + 1) % len(xy)] - a
        span = np.linalg.norm(w) * g
        if not 1.85 <= span <= 54:
            continue
        u = w * g / span
        v = u[::-1] * [1, -1]
        x = np.arange(-9, span + 9.01, 0.25)
        pts = a + (x[:, None, None] * u + offsets[None, :, None] * v) / g
        h = samples(z, pts)
        # The steepest step outside the higher wall may be ground or a roof edge.
        # Require a second raised surface between that step and the wall.
        drop = h[:, 9:-7] - h[:, 13:-3] + 0.6 * (h[:, 10:-6] - h[:, 12:-4])
        k = drop.argmax(1) + 11
        ii = np.arange(len(x))
        level = h[ii, (k + 4) // 2]
        backed = (x >= 0) & (x <= span) & (h[:, :3].mean(1) - level > 0.5)
        supported = (
            (level - h[ii, k + 4] > 1.05)
            & (abs(h[:, 8] - level) < 1.15)
            & (h[ii, k - 2] - h[ii, k + 2] > 0.8)
        )
        if (supported & backed).sum() < 5:
            continue
        votes = backed & supported
        # Remove isolated scan noise without bridging a sustained gap.
        complete = votes.copy()
        complete[1:-1] |= votes[2:] & votes[:-2]
        for begin, end in runs(complete):
            if end - begin < 5:
                continue
            ids = ii[begin:end][votes[begin:end]]
            mid = np.median(level[ids])
            depth = np.median(offsets[k[ids]])
            if depth < 1.95:
                continue
            d = round((depth + 1) * 4)
            core = h[:, 4 + round(1.3 * depth) : 4 + round(3.35 * depth)]
            same = (abs(core - mid) < 0.68).mean(1)
            front = mid - h[:, d + 4]
            active = (same >= 0.56) & (front > 0.85)
            active[1:-1] |= active[2:] & active[:-2]
            for start, stop in runs(active):
                if (
                    min(stop, end) - max(start, begin) < 5
                    or stop - start < 10
                    or start == 0
                    or stop == len(x)
                ):
                    continue
                lo, hi = x[start] - 0.125, x[stop - 1] + 0.125
                # Snap small registration errors, never a several-metre continuation.
                if abs(lo) < 0.52:
                    lo = 0.0
                if abs(hi - span) < 0.52:
                    hi = span
                contact = min(span, hi) - max(0.0, lo)
                if contact < 1.5 or contact / (hi - lo) < 0.28 or not 10 < (hi - lo) * depth < 175:
                    continue
                outer = np.arange(start, stop)
                consistent = abs(offsets[k[outer]] - depth) < 0.67
                if consistent.mean() < 0.46:
                    continue
                depth = np.median(offsets[k[outer[consistent]]])
                info = [
                    (hi - lo) - contact,
                    contact / (hi - lo),
                    same[outer].mean(),
                    same[outer].std(),
                    consistent.mean(),
                    np.median(front[outer]),
                    front[outer].min(),
                    np.std(core[outer]),
                    np.std(offsets[k[outer]]),
                    (abs(core[outer] - mid) < 0.27).mean(),
                    float(np.ptp(level[ids])),
                ]
                yield i, a, np.stack([u, v]), span, lo, hi, depth, info


def refine(item, rgb, z, g):
    """Fit all three exposed sides. A sustained height drop takes precedence over texture."""
    edge, a, frame, span, lo, hi, d, extra = item
    u, v = frame
    t = np.linspace(0.18, 0.82, 19)
    lines = np.stack(
        [
            a + (lo * u + t[:, None] * d * v) / g,
            a + (hi * u + t[:, None] * d * v) / g,
            a + ((lo + (hi - lo) * t[:, None]) * u + d * v) / g,
        ]
    )
    ds = np.arange(-1.125, 1.126, 0.125)
    pts = lines[:, :, None] + ds[None, None, :, None] * np.stack([-u, u, v])[:, None, None, :] / g
    h = samples(z, pts)
    c = samples(rgb, pts).astype("f4")
    drop = np.median(h[:, :, :4], axis=2) - np.median(h[:, :, -4:], axis=2)
    stable = np.max(abs(h[:, :, 0:4] - h[:, :, 1:5]), axis=2) < 0.4
    ok = (drop > 1.05) & stable
    interior = np.median(h[:, :, :4], axis=2)
    dist = ds[4:-4]
    moves = []
    for j, mask in enumerate(ok):
        if mask.sum() < 10:
            moves.append(0.0)
            continue
        photo = np.linalg.norm(c[j, mask, 3:-5] - c[j, mask, 5:-3], axis=2)
        # Choose the last supported edge of the plateau, not the bottom of a blurred slope.
        height = (interior[j, mask, None] - h[j, mask, 4:-4]) / drop[j, mask, None]
        loss = np.median(abs(height - 0.25), axis=0)
        contrast = np.median(np.minimum(photo, 75), axis=0) / 75
        dx = dist[np.argmin(loss - 0.18 * contrast + 0.095 * abs(dist))]
        moves.append(float(np.clip(dx, -0.5, 0.5)))
    if lo != 0.0:
        lo -= moves[0]
    if hi != span:
        hi += moves[1]
    d += moves[2]
    if min(hi, span) - max(lo, 0) < 1.55 or d < 1.8 or hi - lo < 2.4:
        return
    return (
        edge,
        a,
        frame,
        span,
        lo,
        hi,
        d,
        [*extra, *sorted(ok.mean(1)[:2]), ok.mean(1)[2], np.mean(np.abs(moves))],
    )


def shape(p, g, item):
    edge, a, frame, span, lo, hi, d, extra = item
    left = max(0.0, lo)
    right = min(hi, span)

    def coords(points):
        return a + np.array(points) @ frame / g

    # Keep the main roof intact if its next wall protrudes into the rectangle.
    box = coords([(lo, 0), (lo, d), (hi, d), (hi, 0)])
    patch = Polygon(box)
    if p.intersection(patch).area > patch.area * 0.22:
        return
    # Overlap the join by a small strip *inside* both walls, avoiding
    # round-off gaps on oblique edges. No buffer is applied to the outside.
    inset = 0.015
    stitch = Polygon(
        coords(
            [
                (left + inset, -inset),
                (right - inset, -inset),
                (right - inset, 0.08),
                (left + inset, 0.08),
            ]
        )
    )
    full = p.union(stitch).union(patch)
    if full.geom_type != "Polygon" or full.interiors or not full.is_valid:
        return
    full = full.simplify(0.00001, preserve_topology=True)
    if p.difference(full).area > 1e-5:
        return
    # The measuring frame spans the entire outer eave but starts and ends at the wall.
    line = coords([(left, 0), (lo, d), (hi, d), (right, 0)])
    return edge, box, line, full, extra


def candidates(p, rgb, g, z, neighbours, seams=()):
    if (
        z is None
        or neighbours is None
        or not np.isfinite(g)
        or g <= 0
        or not p.is_valid
        or p.is_empty
        or p.geom_type != "Polygon"
        or p.interiors
        or len(p.exterior.coords) > 64
        or z.shape != rgb.shape[:2]
        or not np.isfinite(z).all()
    ):
        return []
    seen = set()
    found = []
    for item in trace(p, g, z):
        key = tuple(np.round([item[0], *item[4:7]], 4))
        if key in seen:
            continue
        seen.add(key)
        item = refine(item, rgb, z, g)
        if not item:
            continue
        geo = shape(p, g, item)
        if not geo:
            continue
        _, box, *_ = geo
        if np.minimum(box, np.array(z.shape[::-1]) - 1 - box).min() * g < 1.55:
            continue
        if wall.clearance(p, box, g, neighbours, seams) != "clear":
            continue
        found.append(geo)
    if not found:
        return []
    raw = wall.field(p, rgb, g, z, [(i, line, "wider") for i, _, line, _, _ in found])
    if raw is None:
        return []
    ids, x = profile.profiles(
        p,
        rgb,
        g,
        z,
        [
            dict(edge=i, ring=line, source="wider", x=f)
            for (i, _, line, _, _), f in zip(found, raw, strict=True)
        ],
    )
    rows = []
    for j, v in zip(ids, x, strict=True):
        edge, box, line, poly, extra = found[j]
        if not np.isfinite(v).all():
            continue
        rows.append(
            dict(
                edge=edge,
                outline=list(poly.exterior.coords),
                part=box.tolist(),
                run=float(extra[0]),
                x=np.round(np.r_[v, extra], 5).tolist(),
            )
        )
    return rows
