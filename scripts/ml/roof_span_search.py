"""Search in each wall frame. A rim can start part way along a wall and end past its corner."""

import cv2
import numpy as np
from shapely import Polygon

from . import roof_eave_runs as runs
from . import roof_surface_components as planes
from .roof_oblique_eaves import samples

# Metres. The depth scale includes the upper roof and space beyond the last tested edge.
Y = np.arange(-1.5, 15.51, 0.25, dtype="f4")


def grid(p, rgb, g, kw):
    if (
        kw.get("surface") is None
        or kw.get("origin") is None
        or kw.get("neighbours") is None
        or p.geom_type != "Polygon"
        or not p.is_valid
        or p.is_empty
        or p.interiors
        or len(p.exterior.coords) > 64
        or not 0.04 <= g <= 0.25
    ):
        return
    origin = np.asarray(kw["origin"], dtype=float)
    if origin.shape != (2,) or not np.isfinite(origin).all():
        return
    z = runs.wall.grid(rgb, g, kw["surface"], origin, kw.get("spacing", 0.5))
    if z is not None:
        return planes.register(p, z, g)[0]


def returns(h, c, x, length):
    """Continue the near-wall floor until the first break and find both side returns.

    Independent of the long outer-edge detector. A partly occluded lip may
    only be visible for a few columns, or touch another object at one side.
    """
    neck = np.median(h[10:14], axis=0)
    good = (x > 0.15) & (x < length - 0.15) & (h[2] - neck > 0.65)
    if good.sum() < 5:
        return
    # The first break defines a limit, never step across a low garden to recover a rim.
    diff = neck[None] - h[13:-5]
    down = (diff > 1.0) & (neck[None] - h[15:-3] > 1.2)
    end = down.argmax(axis=0) + 13
    has = down.any(0)
    depths = Y[end] - 0.25
    accepted = has & good & (depths > 1.7)
    if accepted.sum() < 4:
        return
    # Cluster wall seeds by elevation, not by vegetation or a change of roof colour.
    seen = []
    for k in np.argsort(-cv2.blur(accepted[None].astype("f4"), (7, 1))[0]):
        if not accepted[k] or any(
            abs(neck[k] - a) < 0.52 and abs(depths[k] - b) < 1.0 for a, b in seen
        ):
            continue
        seen.append((neck[k], depths[k]))
        if len(seen) > 9:
            break
        seeds = (abs(neck - neck[k]) < 0.74) & (abs(depths - depths[k]) < 1.05) & has
        if (seeds & good).sum() < 4:
            continue
        depth = float(np.median(depths[seeds & good]))
        inside = h[10 : max(12, round(6 + 4 * depth) - 2)]
        smooth = (abs(inside - neck[k]) < 0.84).mean(0) > 0.61
        valid = (seeds | smooth).astype("u1")[None]
        valid = cv2.morphologyEx(valid, cv2.MORPH_CLOSE, np.ones((1, 4), "u1"))
        for lo, hi in runs.runs(valid[0]):
            if hi - lo < 8 or (seeds[lo:hi] & good[lo:hi]).sum() < 4:
                continue
            a = float(x[lo] - 0.125)
            b = float(x[hi - 1] + 0.125)
            if min(b, length) - max(a, 0) < 1.2 or (b - a) * depth > 205:
                continue
            row = round(6 + depth * 4)
            colour = np.mean(abs(c[row - 1, lo:hi] - c[row + 1, lo:hi]) > 16)
            yield (1.1 + float(seeds[lo:hi].mean()) + 0.16 * float(colour), a, b, depth)


def walls(p, z, rgb, g):
    corners = runs.wall.axes(p)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    for i, a in enumerate(corners):
        side = corners[(i + 1) % len(corners)] - a
        length = np.linalg.norm(side) * g
        if not 1.45 <= length <= 55:
            continue
        u = side * g / length
        v = u[::-1] * [1, -1]
        axis = np.stack((u, v))
        x = np.arange(-10, length + 10.01, 0.25, dtype="f4")
        pts = (a + (Y[:, None, None] * v + x[None, :, None] * u) / g).astype("f4")
        h = cv2.remap(z, pts, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # Find *all* outer drops. A steeper fall on the far side of the garden
        # must not prevent the nearer eave from entering the candidate list.
        drop = h[8:-6] - h[14:]
        if drop.max() < 0.80:
            continue
        c = cv2.remap(gray, pts, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(
            "f4"
        )
        light = abs(c[10:-4] - c[12:-2])
        grad = h[10:-4] - h[12:-2]
        lip = grad + 0.35 * drop + 0.006 * np.minimum(80, light)
        peaks = lip >= cv2.dilate(lip, np.ones((7, 1), "u1")) - 0.02
        rim = peaks & (drop > 0.80) & (grad > 0.19)
        # Both ends must be supported somewhere on the same outer run.
        around = cv2.dilate(rim.astype("u1"), np.ones((5, 1), "u1"))
        active = cv2.morphologyEx(around, cv2.MORPH_CLOSE, np.ones((1, 5), "u1"))
        count = active[:, (x >= 0) & (x <= length)].sum(1)
        cuts = np.flatnonzero((count >= 5) & (Y[11:-3] >= 1.8))
        estimates = list(returns(h, c, x, length))
        for k in cuts:
            for start, end in runs.runs(active[k]):
                if end - start < 9 or min(length, x[end - 1]) - max(0, x[start]) < 1.05:
                    continue
                points = range(start, end)
                support = rim[k, points].sum()
                if support < 2:
                    continue
                d = float(Y[k + 11])
                left, right = float(x[start] - 0.125), float(x[end - 1] + 0.125)
                if end - start > 145 or (right - left) * d > 230:
                    continue
                # A run parallel to another building must stay in the pool only
                # if the band at the outer edge has support near this wall.
                inside = h[11 : k + 10, start:end]
                if not inside.size:
                    continue
                height = h[k + 8, start:end]
                base = h[2, start:end]
                stable = (abs(inside - height) < 1.25).mean(0)
                strength = (
                    np.mean(stable)
                    + (support / (end - start)) * 0.6
                    + 0.05 * np.mean(np.minimum(5, drop[k, start:end]))
                )
                if (base - height > 0.48).mean() < 0.12 and left >= 0 and right <= length:
                    continue
                estimates.append((strength, left, right, d))
        seen = []
        for strength, left, right, d in sorted(estimates, reverse=True):
            if abs(left) < 0.48:
                left = 0.0
            if abs(right - length) < 0.48:
                right = length
            if (right - left) * d < 10.5 or min(length, right) - max(0, left) < 1.2:
                continue
            if any(
                max(abs(left - ll), abs(right - rr)) < 1.15 and abs(d - dd) < 0.95
                for ll, rr, dd in seen
            ):
                continue
            seen.append((left, right, d))
            yield (i, a, axis, length, left, right, d, [strength])
            if len(seen) >= 7:
                break


def proposed(p, rgb, g, z, near, seams=()):
    rects = []
    for item in walls(p, z, rgb, g):
        better = runs.refine(item, rgb, z, g)
        item = better or item
        geo = runs.shape(p, g, item)
        if not geo:
            continue
        i, box, _, poly, _ = geo
        added = (poly.area - p.area) * g * g
        if not 10 <= added <= min(225, p.area * g * g * 0.95):
            continue
        if np.minimum(box, np.asarray(z.shape[::-1]) - 1 - box).min() * g < 1.25:
            continue
        clearance = runs.wall.clearance(p, box, g, near, seams)
        if clearance in ("unknown", "seam"):
            continue
        rects.append(
            dict(
                edge=i, part=box.tolist(), outline=list(poly.exterior.coords), clearance=clearance
            )
        )
    if rects:
        x = measure(p, rgb, g, z, near, rects)
        for q, f in zip(rects, x, strict=True):
            q["x"] = f
    return rects


def supports(z, boxes, g):
    """Sample all the way across the proposed surface. Normalised distances below."""
    a, b, c, d = boxes.transpose(1, 0, 2)
    side = np.linspace(0.11, 0.89, 17)[None, :, None]
    start = a[:, None] + side * (d - a)[:, None]
    end = b[:, None] + side * (c - b)[:, None]
    delta = end - start
    depth = np.linalg.norm(delta, axis=2) * g
    s = np.linspace(0, 1, 25)
    middle = start[:, :, None] + s[None, None, :, None] * delta[:, :, None]
    before = (
        start[:, :, None]
        - np.array([1.1, 0.65, 0.35])[None, None, :, None]
        * (delta / depth[:, :, None])[:, :, None]
    )
    after = (
        end[:, :, None]
        + np.array([0.55, 0.90, 1.35])[None, None, :, None]
        * (delta / depth[:, :, None])[:, :, None]
    )
    return samples(z, np.concatenate([before, middle, after], axis=2))


def separation(h):
    # A sustained low interval before a second rise, measured over the full
    # span and on individual transects. A staircase without a dip has no rise.
    smooth = (h[:, :, 4:24] + h[:, :, 5:25] + h[:, :, 6:26]) / 3
    trough = np.minimum.accumulate(smooth, axis=2)
    climb = np.max(smooth - trough, axis=2)
    outside = np.median(h[:, :, -2:], axis=2)
    valley = smooth.min(2)
    at_end = np.median(h[:, :, 20:26], axis=2)
    above = at_end - outside
    drop = at_end - valley
    low = (smooth < outside[:, :, None] + 1.1).mean(2)
    broken = (climb > 1.30) & (drop > 1.10) & (low > 0.16) & (above > 1.2)
    return np.stack(
        [
            np.median(climb, axis=1),
            np.median(drop, axis=1),
            np.median(above, axis=1),
            np.median(low, axis=1),
            broken.mean(1),
            np.mean(climb > 1.1, axis=1),
            np.median(valley - outside, axis=1),
        ],
        axis=1,
    )


def gap(x):
    # Do not call a shadow or an isolated skylight a break.
    return bool(x[4] >= 0.58 and x[0] > 1.65 and x[1] > 1.50 and x[3] >= 0.20)


def measure(p, rgb, g, z, near, options):
    boxes = np.array([q["part"] for q in options])
    count = len(options)
    a, b, c, d = boxes.transpose(1, 0, 2)
    depth = np.linalg.norm(a - b, axis=1) * g
    width = np.linalg.norm(a - d, axis=1) * g
    h = supports(z, boxes, g)
    middle = h[:, :, 7:24]
    level = np.median(middle, axis=(1, 2))
    # Describe attachment from both ends. A late rise receives a separate veto.
    cols = [separation(h), depth, width, width * depth, depth / width]
    anchors = runs.wall.axes(p)
    shared = []
    for q, box, w in zip(options, boxes, width, strict=True):
        k = q["edge"]
        lo, hi = (anchors[[k, (k + 1) % len(anchors)]] - box[0]) @ (box[3] - box[0]) * g * g / w
        length = min(hi, w) - max(lo, 0)
        dist = min((Polygon(box).distance(n) * g for n in near), default=30.0)
        shared.append([length, length / w, length / (hi - lo), max(0, lo, w - hi), min(15, dist)])
    cols.append(shared)
    back = np.mean(h[:, :, :2], axis=2)
    inner = np.median(h[:, :, 7:12], axis=2)
    front = np.median(h[:, :, 21:25], axis=2)
    far = np.median(h[:, :, -2:], axis=2)
    step = back - inner
    for v in (
        step,
        inner - front,
        front - far,
        inner - far,
        abs(inner - level[:, None]),
        np.std(middle, axis=2),
        np.abs(np.diff(middle, axis=2)).max(2),
        np.maximum(inner - h[:, :, 3:8].min(2), 0),
    ):
        cols.extend(
            [
                v.mean(1),
                np.median(v, axis=1),
                np.std(v, axis=1),
                np.mean(v > 0.6, 1),
                np.mean(v > 1.6, 1),
            ]
        )
    # Four rims. Evidence on two short sides is symmetric under reflection.
    u = (d - a) / width[:, None]
    v = (b - a) / depth[:, None]
    ends = np.stack([c, d, b, c], axis=1)
    starts = np.stack([b, a, a, d], axis=1)
    outer = np.stack([v, -v, -u, u], axis=1)
    t = np.linspace(0.12, 0.88, 19)[None, None, :, None]
    edge = starts[:, :, None] + t * (ends - starts)[:, :, None]
    shifts = np.asarray([-1, -0.65, -0.4, -0.16, 0, 0.16, 0.4, 0.65, 1, 1.22])
    points = edge[:, :, :, None] + outer[:, :, None, None] * shifts[None, None, None, :, None]
    height = samples(z, points)
    pix = samples(rgb, points).astype("f4")
    color = np.linalg.norm(pix[:, :, :, :-2] - pix[:, :, :, 2:], axis=4)
    drop = height[:, :, :, :2].mean(3) - height[:, :, :, -2:].mean(3)
    match = np.abs(height[:, :, :, 1] - level[:, None, None])
    peak = color[:, :, :, 2:6].max(3)
    gradient = np.abs(height[:, :, :, :-2] - height[:, :, :, 2:])
    for value in [
        drop,
        abs(drop),
        (drop > 1.1),
        (drop < -0.7),
        match < 0.65,
        peak,
        peak > 40,
        gradient.max(3),
        abs(gradient.argmax(3) - 3.5),
        np.abs(color.argmax(3) - gradient.argmax(3)),
    ]:
        v = value.mean(2)
        cols.append(np.column_stack([v[:, :2], v[:, 2:].min(1), v[:, 2:].max(1)]))
    # Visible material and a vegetation check inside the candidate, using raw colours.
    mid = a[:, None] + t[:, 0] * (d - a)[:, None]
    patch = samples(
        rgb,
        mid[:, :, None]
        + np.linspace(0.14, 0.86, 13)[None, None, :, None] * (b - a)[:, None, None],
    ).astype("f4")
    red, green, blue = patch.transpose(3, 0, 1, 2)
    light = patch.mean(3)
    vegetation = (green - red > 7) & (green - blue > 9)
    gray = np.ptp(patch, axis=3)
    for layer in [light, vegetation, light < 42, gray, gray < 15, np.abs(np.diff(light, axis=2))]:
        cols.extend([layer.mean((1, 2)), layer.std((1, 2))])
    # Does a single low plane explain all three sides? Compare the entire
    # main eave, not just the patch directly above a bright roof.
    seg = np.roll(anchors, -1, axis=0) - anchors
    lengths = np.linalg.norm(seg, axis=1)
    good = lengths * g > 1.5
    offsets = seg[good, ::-1] * [-1, 1] / lengths[good, None]
    eaves = anchors[good, None] + seg[good, None] * t[0] + offsets[:, None] * 0.78 / g
    high = samples(z, eaves)
    near = np.quantile(high, [0.16, 0.5, 0.85])
    falls = np.median(drop, axis=2)
    exterior = falls[:, [0, 2, 3]]
    edge_agree = (
        (abs(gradient.argmax(3) - color.argmax(3)) <= 2) & (peak > 37) & (gradient.max(3) > 0.45)
    )
    for v in (edge_agree, (match < 0.5) & (drop > 1.2), peak > 65):
        side = v.mean(2)[:, [0, 2, 3]]
        cols.extend([side.min(1), side.mean(1), np.median(side, axis=1)])
    measures = np.asarray(shared)
    cols.extend(
        [
            near[0] - level,
            near[1] - level,
            near[2] - level,
            np.ptp(exterior, axis=1),
            np.median(exterior, axis=1),
            np.min(exterior, axis=1),
            np.minimum(depth, width),
            np.maximum(depth, width),
            depth * width / (p.area * g * g),
            np.maximum(0, np.median(step, axis=1)) * measures[:, 1],
            np.std(high) * np.ones(count),
        ]
    )
    feats = np.column_stack(cols)
    if len(feats) != count or not np.isfinite(feats).all():
        raise ValueError("Bad cover features")
    return feats.astype("f4")


def barrier(p, z, g, q):
    """Only challenge an existing addition with an identifiable wall and full evidence."""
    if z is None or not q or not q.get("part") or q.get("confirmed") or not q.get("review"):
        return None
    points = np.array(q["part"])
    if len(points) == 5 and np.allclose(points[0], points[-1]):
        points = points[:-1]
    if points.shape != (4, 2):
        return None
    if (
        max(
            abs(np.linalg.norm(points[1] - points[0]) - np.linalg.norm(points[2] - points[3]))
            * g,
            abs(np.linalg.norm(points[3] - points[0]) - np.linalg.norm(points[2] - points[1]))
            * g,
        )
        > 0.8
    ):
        return None
    if np.minimum(points, np.array(z.shape[::-1]) - points - 1).min() * g < 1.3:
        return None
    if np.linalg.norm(points[1] - points[0]) * g < 3.0:
        return None
    shape = Polygon(points)
    if not shape.is_valid or p.intersection(shape).area > 0.05 * shape.area:
        return None
    return separation(supports(z, points[None], g))[0].tolist()
