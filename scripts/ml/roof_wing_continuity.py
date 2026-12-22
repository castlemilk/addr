"""Complete interrupted eaves on a single roof surface. Pixel coordinates, distances in m."""

import numpy as np
from shapely.geometry import Polygon

from .roof_level_support import mag
from .roof_missing_wings import unit


def refit_main(p, panels, lines, g):
    """Resolve a rotated, stepped outline against two eaves and a crossing cover.

    In the cover's local frame, the long outside wall and the stepped front
    are independently measured. Only report the visible part. The fourth
    side of the cover is a shared boundary, never a bridge across it.
    """
    if p.interiors or len(panels) != 1 or not panels[0]["display"]:
        return
    box = np.array(panels[0]["points"])
    if len(box) != 4 or min(panels[0]["support"]) < 0.65:
        return
    pts = np.array(p.exterior.coords[:-1])
    if len(pts) != 8:
        return
    if not p.exterior.is_ccw:
        pts = pts[::-1]
    for j in range(4):
        b = np.roll(box, -j, axis=0)
        basis = unit(b[[1, 3]] - b[0])
        if abs(basis[0] @ basis[1]) > 0.01:
            continue
        w, h = (b[2] - b[0]) @ basis.T * g
        uv = (pts - b[0]) @ basis.T * g
        # Move the inward turn that sits under the cover to index 2.
        q = np.roll(uv, -(np.argmin(mag(uv - [w / 2, h])) - 2), axis=0)
        edges = np.roll(q, -1, axis=0) - q
        dirs = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [-1, 0], [0, -1], [-1, 0], [0, -1]])
        if ((unit(edges) * dirs).sum(1) < 0.94).any():
            continue
        if not (
            0 < q[1, 0] < w
            and 0 < q[1, 1] < h
            and 0 < q[2, 0] < w
            and abs(q[2, 1] - h) < 2
            and q[0, 0] < -2
            and q[4, 0] > w + 1
            and q[4, 1] > h + 2
        ):
            continue
        angle = np.degrees(np.arccos(np.clip(unit(edges[7]) @ dirs[7], -1, 1)))
        if not 4 < angle < 19:
            continue
        z = (lines - b[0]) @ basis.T * g

        def eave(idx, dirs=dirs, z=z, q=q):
            d = dirs[idx]
            n = d[::-1] * [1, -1]
            a = z @ d
            c = z @ n
            ends = np.sort(a, axis=1)
            expected = q[[idx, (idx + 1) % len(q)]]
            lo, hi = expected @ d
            span = ends[:, 1] - ends[:, 0]
            gap = abs(c.mean(1) - expected.mean(0) @ n)
            valid = (
                (np.ptp(c, axis=1) < 0.065 * span)
                & (gap < 1.65)
                & (span > 0.66 * (hi - lo))
                & (span > 4)
            )
            diff = abs(ends - [lo, hi]).max(1)
            valid &= diff < 2.3
            if not valid.any():
                return None
            k = np.argmin(np.where(valid, gap + 0.35 * diff - 0.10 * span, np.inf))
            return ends[k, :, None] * d + c[k].mean() * n

        side, front = eave(7), eave(4)
        if side is None or front is None:
            continue
        x, y = side[0]
        a, r = front[1]
        right = front[0, 0]
        top = side[1, 1]
        if not (
            x + 2 < a < right - 2
            and 0.35 < r - y < 2.8
            and right > w + 0.6
            and 0 < top < h - 1
            and r > h + 1
        ):
            continue
        # Demand a third visible run returning from the open end of the side.
        delta = z - [x, y]
        join = (
            (np.abs(delta[:, :, 1]).max(1) < 0.5)
            & (np.abs(delta[:, :, 0]).min(1) < 0.65)
            & (delta[:, :, 0].max(1) > 1.4)
        )
        if not join.any():
            continue
        fit = (
            np.array(
                [[x, top], [0, top], [0, h], [w, h], [right, h], [right, r], [a, r], [a, y], [x, y]]
            )
            @ basis
            / g
            + b[0]
        )
        fit[[2, 3]] = b[[3, 2]]
        main = Polygon(fit)
        if not main.is_valid or main.intersection(Polygon(box)).area > 1e-6:
            continue
        if main.intersection(p).area < 0.65 * max(p.area, main.area):
            continue
        return dict(
            ring=fit.tolist(),
            angle=float(angle),
            front=float(r - y),
            anchors=[float(y - top), float(right - a)],
        )


def continuity(rgb, g, rectangles):
    """Sample both returning eaves before, across and beyond a proposed join.

    Each strip runs from inner left to outer left to outer right to inner
    right. The descriptor uses metric offsets, not absolute coordinates,
    side lengths, trial identities or scene metadata.
    """
    from .roof_level_support import sample

    z = np.asarray(rectangles)
    along, across = z[:, 3] - z[:, 0], z[:, 1] - z[:, 0]
    u, v = unit(along), unit(across)
    t = np.linspace(0.055, 0.945, 14)

    def at(base, delta):
        return base[:, None] + delta[:, None] * t[None, :, None]

    def strip(line, normal):
        return sample(
            rgb,
            line[:, :, None, :]
            + normal[:, None, None, :] * np.arange(-6, 7)[None, None, :, None] * 0.14 / g,
        )

    def stats(x):
        ordered = np.sort(x, axis=1)
        return np.stack([x.mean(1), ordered[:, 2], ordered[:, 7], ordered[:, 11]], axis=-1)

    def profile(line, normal):
        values = strip(line, normal)
        gradient = values[:, :, 4:] - values[:, :, :-4]
        energy = mag(gradient)
        edge = gradient.mean(1)
        features = [
            stats(energy[:, :, 4]),
            stats(energy[:, :, 2:7].max(2)),
            energy.mean(1),
            mag(edge),
            stats(mag(values[:, :, 1:5].mean(2) - values[:, :, 8:12].mean(2))),
            stats(values[:, :, 6].mean(-1) - 0.5 * (values[:, :, 1] + values[:, :, -2]).mean(-1)),
        ]
        return np.concatenate(features, axis=1)

    def side(start, n):
        extension = profile(at(start, across), n)
        back = profile(at(start, -v * 1.9 / g), n)
        return np.column_stack([extension, back, extension - back])

    left, right = side(z[:, 0], -u), side(z[:, 3], u)
    end = profile(at(z[:, 1], along), v)
    seam = profile(at(z[:, 0], along), v)
    lattice = at(z[:, 0], along)[:, :, None, :]

    def grid(vec):
        return sample(rgb, lattice + vec[:, None, None, :] * t[None, None, :, None])

    inside = grid(-v * 1.45 / g)
    outside = grid(across)
    beyond = sample(
        rgb,
        lattice
        + across[:, None, None, :]
        + v[:, None, None, :] * t[None, None, :, None] * 1.15 / g,
    )

    def colour(x):
        return x / (0.08 + x.mean(-1, keepdims=True))

    def compare(x, y):
        out = []
        for i, j in [(x, y), (colour(x), colour(y))]:
            out += [
                stats(mag(i.mean(2) - j.mean(2))),
                stats(mag(i - j).mean(2)),
                stats(mag(i.std(2) - j.std(2))),
            ]
        return np.column_stack(out)

    green = outside[:, :, :, 1] - np.maximum(outside[:, :, :, 0], outside[:, :, :, 2])
    return np.column_stack(
        [
            np.minimum(left, right),
            np.maximum(left, right),
            end,
            seam,
            end - seam,
            compare(inside, outside),
            compare(outside, beyond),
            stats(green.mean(2)),
            stats(green.max(2)),
            stats(mag(outside[:, :, 1:] - outside[:, :, :-1]).mean(2)),
        ]
    ).astype("f4")


def runs(lines, along, out, origin, g):
    # Return spans and their perpendicular offsets in the local roof frame.
    coords = (lines - origin) @ np.stack([out, along], axis=1) * g
    d = np.abs(coords[:, 1] - coords[:, 0])
    z = coords[d[:, 1] < 0.15 * d[:, 0]]
    return np.column_stack([z[:, :, 0].min(1), z[:, :, 0].max(1), z[:, :, 1].mean(1)])


def cap_extension(q, lines, axis, g):
    """Follow the two parallel sides of a cut-off wing to their shorter stop."""
    a, b = q[:2]
    edge = unit(b - a)
    j = np.argmax(abs(axis @ edge))
    u = axis[j] * np.sign(axis[j] @ edge)
    v = u[::-1] * [1, -1]
    width = (b - a) @ u * g
    if not (2.4 < width < 12 and edge @ u > 0.985):
        return
    sides = np.array([a - q[-1], b - q[2]])
    if (unit(sides) @ v).min() < 0.98 or mag(sides).min() * g < 2.2:
        return
    centre = (a + b) / 2
    rail = runs(lines, u, v, centre, g)
    pairs = []
    for point, sign in [(a, -1), (b, 1)]:
        shift = (point - centre) @ v * g
        relative = (rail[:, 2] - sign * width / 2) * sign
        possible = rail[
            (rail[:, 0] - shift < 0.50)
            & (rail[:, 1] - shift > 0.38)
            & (relative < 1.75)
            & (relative > -1.75)
        ]
        best = None
        for lo, hi, c in possible:
            # Some gutters break up into multiple short segments.
            strand = rail[abs(rail[:, 2] - c) < 0.36]
            for start_run, h, _ in strand[np.argsort(strand[:, 0])]:
                if start_run <= hi + 0.48:
                    hi = max(hi, h)
            rear = strand[(strand[:, 1] >= lo - 0.48) & (strand[:, 0] < lo)]
            start = min(lo, rear[:, 0].min(initial=lo))
            score = min(hi, 10) + min(-start, 1.6) - abs(c - sign * width / 2) * 1.35
            if best is None or score > best[0]:
                best = (score, hi, c, start)
        if best is None:
            return
        pairs.append(best)
    (_, ha, ca, sa), (_, hb, cb, sb) = pairs
    reach = min(ha, hb)
    if not (
        0.74 < reach < 22
        and max(sa, sb) < 0.35
        and min(sa, sb) < -0.75
        and 0.72 * width < cb - ca < 1.35 * width
    ):
        return
    # A strong existing edge across the current stop is evidence for a
    # separate surface even when both side runs line up.
    cross = runs(lines, v, u, centre, g)
    spans = np.minimum(cross[:, 1], cb) - np.maximum(cross[:, 0], ca)
    if np.any((abs(cross[:, 2]) < 0.52) & (spans > 0.55 * (cb - ca))):
        return
    # Keep a nearby shoulder instead of moving both its corners to a
    # parallel inner gutter line.
    anchor = (q[[-1, 2]] - centre) @ u * g
    c = np.array([ca, cb])
    c = np.where(abs(anchor - c) < 0.68, anchor, c)
    end = centre + (reach * v + c[:, None] * u) / g
    if ((end - q[:2]) @ v * g).min() < 0.3:
        return
    start = centre + c[:, None] * u / g
    ring = np.vstack([end, q[2:]])
    rect = np.array([start[0], end[0], end[1], start[1]])
    return "rails", rect, ring, [float(reach), float(ha), float(hb), float(-sa), float(-sb)]


def interrupted_corner(q, lines, axis, g):
    """A diagonal bite between a long eave and its surviving return."""

    def orient(x):
        return unit(x)

    for mirror in (False, True):
        s = q if not mirror else np.roll(q[::-1], 3, axis=0)
        a, b, c = s[:3]
        ab, bc, back, far = map(orient, [b - a, c - b, a - s[-1], s[3] - c])
        if abs(bc @ far) > 0.20 or abs(back @ bc) < 0.955:
            continue
        if not (0.30 < ab @ bc < 0.94 and ab @ far > 0.26 and abs(back @ far) < 0.30):
            continue
        if min(mag(c - b), mag(s[3] - c)) * g < 1.9 or mag(a - s[-1]) * g < 0.85:
            continue
        j = np.argmax(abs(axis @ bc))
        u = axis[j] * np.sign(axis[j] @ bc)
        v = axis[1 - j] * np.sign(axis[1 - j] @ far)
        if u @ bc < 0.98 or v @ far < 0.985:
            continue
        depth = (c - a) @ v * g
        width = (c - b) @ u * g
        if not 0.65 < depth < 4 or not 1.9 < width < 10:
            continue
        tip = a + ((c - a) @ u) * u
        # The existing eave needs a visible continuation to the new corner.
        r = runs(lines, u, v, c, g)
        outer = (abs(r[:, 2]) < 0.38) & (r[:, 0] < -depth * 0.6) & (r[:, 1] > -0.45)
        if not outer.any():
            continue
        rect = np.array([b, b - depth * v / g, tip, c])
        ring = np.vstack([a, tip, s[3:]])
        return "bevel", rect, ring, [float(depth), float(width)]


def inset(q, lines, rgb, offset, g):
    """Join two visible runs of the same eave across a canopy interruption."""
    if len(q) < 7:
        return
    a, b, c, d = q[:4]
    u = unit(c - b)
    v = u[::-1] * [1, -1]
    if min(unit(a - b) @ v, unit(d - c) @ v, unit(a - q[-1]) @ u, unit(q[4] - d) @ u) < 0.976:
        return
    left, right = mag(a - q[-1]) * g, mag(q[4] - d) * g
    width = mag(c - b) * g
    depths = np.array([a - b, d - c]) @ v * g
    if min(left, right) < 1.55 or not 1.8 < width < 11 or min(depths) < 0.65 or max(depths) > 5:
        return
    if abs(depths[0] - depths[1]) > 1.15:
        return
    rail = runs(lines, v, u, b, g)
    measurements = []
    outer = []
    for i, (lo, hi) in enumerate([(-left, 0), (width, width + right)]):
        span = np.minimum(rail[:, 1], hi) - np.maximum(rail[:, 0], lo)
        valid = (
            (rail[:, 2] > 0.52)
            & (rail[:, 2] <= depths[i] + 0.25)
            & (abs(rail[:, 2] - depths[i]) < 1.4)
        )
        valid &= span > 0.35 * (hi - lo)
        if not valid.any():
            return
        sel = rail[np.argmax(np.where(valid, span - 0.55 * abs(rail[:, 2] - depths[i]), -np.inf))]
        measurements.append([sel[:2].mean(), sel[2]])
        outer.append(sel[i])
    (x, y), (x1, y1) = measurements
    slope = (y1 - y) / (x1 - x)
    if abs(slope) > 0.10:
        return
    reach = y + slope * (np.array([0, width]) - x)
    if min(reach) < 0.5 or np.max(reach - depths) > 0.25:
        return
    reach = np.minimum(depths, reach)
    ends = np.array([b, c]) + v * reach[:, None] / g
    # A deep symmetrical setback can be a genuine courtyard.
    grid = (
        b
        + np.linspace(0.1, 0.9, 17)[:, None, None] * (c - b)
        + v * np.linspace(0.05, 0.95, 13)[None, :, None] * min(reach) / g
    )
    from .roof_level_support import sample

    colour = sample(rgb, (grid + offset)[None])[0]
    leaf = colour[:, :, 1] - np.maximum(colour[:, :, 0], colour[:, :, 2]) > 0.012
    canopy = leaf.mean()
    if canopy < 0.18:
        return
    rect = np.array([b, *ends, c])
    ring = np.vstack([a, ends, d, q[4:]])
    # Do not leave little ears at the old ends of a canopy cut. When both
    # visible gutters are inset, trace one eave between the two actual
    # returns. Keep an end projection only at a measured transverse run.
    if np.min(depths - reach) > 0.35:
        cross = runs(lines, u, v, b, g)
        corners = []
        steps = []
        for i, (tip, limit) in enumerate(zip(outer, [-left, width + right], strict=True)):
            height = y + slope * (tip - x)
            supported = (
                (np.abs(cross[:, 2] - tip) < 0.55)
                & (cross[:, 0] < height + 0.20)
                & (cross[:, 1] > height - 0.20)
            )
            if not supported.any():
                return
            run = cross[np.argmin(np.where(supported, abs(cross[:, 2] - tip), np.inf))]
            loc = run[2]
            step = abs(loc - limit) > 0.65
            if step and (run[1] < depths[i] - 0.35 or not -left < loc < width + right):
                return
            if not step:
                loc = limit
            point = b + (u * loc + v * (y + slope * (loc - x))) / g
            corners.append(point)
            steps.append([b + (u * loc + v * depths[i]) / g] if step else [])
        ring = np.array(
            [*steps[0], *corners, *steps[1], *q[4 if steps[1] else 5 : len(q) if steps[0] else -1]]
        )
    return "canopy", rect, ring, [float(canopy), float(min(reach)), float(width)]


def completions(p, lines, rgb, offset, g):
    """Return bounded alternate footprints with their independent scoring strips."""
    from .roof_level_support import axes

    if p.interiors or not p.is_valid:
        return []
    axis = axes(lines, p.bounds)
    if axis is None:
        return []
    simple = p.simplify(0.23 / g)
    pts = np.array(simple.exterior.coords[:-1])
    if not simple.exterior.is_ccw:
        pts = pts[::-1]
    if len(pts) < 4:
        return []
    rows = []
    for j in range(len(pts)):
        q = np.roll(pts, -j, axis=0)
        for result in (
            cap_extension(q, lines, axis, g),
            interrupted_corner(q, lines, axis, g),
            inset(q, lines, rgb, offset, g),
        ):
            if result is None:
                continue
            kind, rect, ring, info = result
            poly = Polygon(ring)
            if not poly.is_valid or not Polygon(rect).is_valid:
                continue
            # Preserve every unaffected original vertex, including tiny steps.
            add = poly.difference(simple)
            if add.is_empty or (
                add.geom_type != "Polygon" and sum(z.area * g * g > 0.01 for z in add.geoms) != 1
            ):
                continue
            cut = simple.difference(poly)
            if cut.area > (0.60 if kind == "canopy" else 0.18) * add.area or cut.area * g * g > max(
                2, 0.05 * p.area * g * g
            ):
                continue
            revised = poly if p.equals(simple) else p.union(add).difference(cut).simplify(0.02 / g)
            if revised.geom_type != "Polygon" or revised.interiors or not revised.is_valid:
                continue
            area = revised.difference(p).area
            if not 0.58 < area * g * g or area > min(1.05 * p.area, 125 / g**2):
                continue
            if (rect + offset < 1).any() or (
                rect + offset >= np.array(rgb.shape[:2][::-1]) - 1
            ).any():
                continue
            rows.append(
                dict(
                    kind=kind,
                    ring=list(revised.exterior.coords[:-1]),
                    strip=rect.tolist(),
                    info=info,
                )
            )
    return rows


def evaluate_candidates(p, lines, rgb, offset, g, old):
    """The first stage proposes shapes, the second stage only sees the aerial.

    Previous wing proposals provide a second path for stepped roofs with
    no measurable parallel pair. Their original level veto is preserved.
    """
    from .roof_level_support import sample

    options = completions(p, lines, rgb, offset, g)
    for i, opt, prob, level in old:
        if opt.kind == "wing" and prob > 0.5 and level < 0.15:
            options.append(
                dict(
                    kind="wing",
                    strip=opt.points.tolist(),
                    ring=opt.ring.tolist(),
                    info=[float(prob), float(level)],
                    index=int(i),
                )
            )
    if not options:
        return [], None
    rect = np.array([z["strip"] for z in options]) + offset
    t = np.linspace(0.02, 0.98, 19)
    grid = (
        rect[:, 0, None, None]
        + (rect[:, 3] - rect[:, 0])[:, None, None] * t[:, None, None]
        + (rect[:, 1] - rect[:, 0])[:, None, None] * t[None, :, None]
    )
    col = sample(rgb, grid)
    green = (col[:, :, :, 1] - np.maximum(col[:, :, :, 0], col[:, :, :, 2]) > 0.012).mean((1, 2))
    for z, leaf in zip(options, green, strict=True):
        z["leaf"] = float(leaf)
        z["ratio"] = Polygon(z["strip"]).area / p.area
    return options, continuity(rgb, g, rect)


def evidence(z, probability, risk):
    """Decide which candidates have sufficient physical support to rank."""
    mode = z["kind"]
    if risk >= 0.15:
        return 0.0
    if mode == "wing":
        return float(z["selector"] * z["imageScore"] * (1 - z["info"][1]))
    if mode == "bevel" and z["leaf"] < 0.10:
        return 0.0
    if mode == "rails":
        reach, h1, h2, s1, s2 = z["info"]
        # Long cut-off corridors or an obscured end where both rails stop
        # together. Never let a short gutter fragment grow an intact roof.
        long = reach > 6.0 and min(s1, s2) > 1 and max(h1, h2) > 1.5 * reach and z["ratio"] > 0.2
        # A foliage interruption leaves a visible back-run on one side
        # and a short reappearance on the other. Both must stop together.
        broken = 0 < min(s1, s2) < reach < max(s1, s2)
        similar = abs(h1 - h2) < 0.5 and min(h1, h2) > 0.66 * max(h1, h2)
        if not long and not (broken and similar and z["leaf"] > 0.10 and z["ratio"] > 0.20):
            return 0.0
        if long and probability < 0.80:
            return 0.0
    if mode == "canopy" and z["leaf"] > 0.65:
        return 0.0
    return float(probability * (1 - risk))


def wing_features(rgb, g, p, options, lines):
    """Evidence for a stepped wing, including support for both return walls."""
    from .roof_level_support import edge_support, photo_features

    rect = np.array([a.points for a in options])
    physical = []
    pts = np.array(p.exterior.coords[:-1])
    for z in rect:
        a, b, c, d = z
        outward = unit(b - a)
        span = unit(d - a)
        u = (pts - a) @ span * g
        v = (pts - a) @ outward * g
        width = mag(d - a) * g
        depth = mag(b - a) * g
        shoulders = []
        for pos in [0, width]:
            near = np.hypot(u - pos, v)
            shoulders.append(
                [
                    near.min(),
                    abs((u - pos)[np.abs(v) < 0.18]).min(initial=15.0),
                    np.hypot(u - pos, v - depth).min(),
                ]
            )
        support = edge_support(lines, z, g)
        physical.append(
            [
                width,
                depth,
                min(width, depth) / max(width, depth),
                support[1],
                support[3],
                min(support[0::2]),
                max(support[0::2]),
                *np.min(shoulders, axis=0),
                *np.max(shoulders, axis=0),
            ]
        )
    return np.column_stack(
        [continuity(rgb, g, rect), photo_features(rgb, g, options), physical]
    ).astype("f4")


def return_support(physical):
    # Last thirteen columns of wing_features. A wing projecting from a step
    # reuses one corner and ends within a longer eave. Full-width shifts or
    # isolated additions instead need both visible returns.
    near, far, weaker = physical[7], physical[10], physical[5]
    return bool((near < 0.2 and far > 0.4) or weaker > 0.5)


def eligible(z, floors):
    if z["score"] <= floors[z["kind"]]:
        return False
    return z["kind"] != "wing" or (z["returns"] and z["prob"] > 0.30)
