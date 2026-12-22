"""Photo evidence for associating adjacent roof surfaces. Units are metres unless specified."""

import numpy as np
from shapely.geometry import Polygon

from .roof_footprint_parts import parallel_runs, strongest_run
from .roof_level_support import edge_support, mag, sample, segments
from .roof_missing_wings import proposals, unit


def secondary_examples(p, lines, g):
    """Mine real parallel edges near the existing gutter, including short returns.
    Use this wider search for hard examples on the training split only.
    """
    pts = np.array(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        pts = pts[::-1]
    for i, a in enumerate(pts):
        b = pts[(i + 1) % len(pts)]
        span = mag(b - a) * g
        if span < 2:
            continue
        u = unit(b - a)
        v = u[::-1] * [1, -1]
        seen = set()
        for lo, hi, depth in parallel_runs(lines, a, u, v, g):
            if not 0.85 < depth < 11 or lo < -1 or hi > span + 1:
                continue
            lo = 0 if lo < 0.55 else lo
            hi = span if hi > span - 0.55 else hi
            key = tuple(np.round(np.array([lo, hi, depth]) * 1.5))
            if key in seen or hi - lo < 1.9:
                continue
            seen.add(key)
            left, right = a + lo * u / g, a + hi * u / g
            pts4 = np.array([left, left + v * depth / g, right + v * depth / g, right])
            part = Polygon(pts4)
            if part.intersection(p).area > 1.0e-6 or part.area > p.area:
                continue
            yield pts4


def features(rgb, lines, p, quad, g):
    """Judge returns, how far each line continues beyond the bay, the
    radiometry of the shared edge and any gutter, shadow or vegetation gap.
    Inputs contain only the starting outline, image and proposed rectangle.
    """
    q = np.asarray(quad, dtype=float)
    a, b, c, d = q
    width = mag(d - a) * g
    depth = (mag(b - a) + mag(c - d)) * g / 2
    u = unit(d - a)
    v = u[::-1] * [1, -1]
    if (b - a) @ v < 0:
        v = -v
    starts = np.array(p.exterior.coords[:-1])
    ends = np.roll(starts, -1, 0)
    u0 = (starts - a) @ u * g
    v0 = (starts - a) @ v * g
    along = unit(ends - starts)
    shared = (np.abs(along @ u) > 0.985) & (np.maximum(abs(v0), abs(np.roll(v0, -1))) < 0.45)
    overlap = abs(np.clip(u0, 0, width) - np.clip(np.roll(u0, -1), 0, width))
    support = edge_support(lines, q, g)
    dist = np.min(mag(q[[0, 3], None] - starts[None]), axis=1) * g
    base = [
        width,
        depth,
        width / depth,
        depth / width,
        p.area * g * g,
        Polygon(q).area / p.area,
        len(starts),
        np.sum(overlap[shared]) / width,
        np.sum((mag(ends - starts) * g)[shared]) / width,
        *sorted(dist),
        float((dist < 0.45).sum()),
        support[1],
        support[3],
        min(support[0::2]),
        max(support[0::2]),
        sum(support),
        np.mean(v0 > 0.5),
        np.max(v0),
        -min(v0),
    ]
    # Check for continuous linear rails both outside and across the presumed join.
    for i in range(4):
        x, y = q[i], q[(i + 1) % 4]
        vec = unit(y - x)
        length = g * mag(y - x)
        runs = parallel_runs(lines, x, vec, vec[::-1] * [1, -1], g)
        r = runs[abs(runs[:, 2]) < 0.45]
        past = np.maximum(0, -r[:, 0]) + np.maximum(0, r[:, 1] - length)
        inside = np.maximum(0, np.minimum(length, r[:, 1]) - np.maximum(r[:, 0], 0))
        base.extend(
            [np.max(inside, initial=0) / length, np.max(past[inside > 0.6], initial=0) / length]
        )
    # Measure support at multiple distances on both sides. Avoid filling a
    # continuous gap just because the materials at either end look alike.
    f = np.linspace(0.09, 0.91, 19)[:, None, None]
    inner = a + (d - a) * f
    outer = b + (c - b) * f
    band = np.linspace(-1.6, 1.6, 27)[None, :, None]
    seam = sample(rgb, (inner + v * band / g)[None])[0]
    end = sample(rgb, (outer + v * band / g)[None])[0]
    section = sample(
        rgb, (inner + (outer - inner) * np.linspace(0.08, 0.92, 17)[None, :, None])[None]
    )[0]
    for z in [seam, end, section]:
        lum = z.mean(2)
        green = z[:, :, 1] - z[:, :, [0, 2]].mean(2)
        jump = mag(z[:, 2:] - z[:, :-2])
        mid = z.shape[1] // 2
        shadow = np.minimum(lum[:, :4].mean(1), lum[:, -4:].mean(1)) - lum[
            :, mid - 3 : mid + 4
        ].min(1)
        base.extend(
            [
                lum.mean(),
                lum.std(),
                lum.mean(0).min(),
                lum.mean(0).max(),
                lum.std(0).mean(),
                lum.std(1).mean(),
                (lum < 0.18).mean(),
                (lum < 0.29).mean(),
                (green > 0.045).mean(),
                (green > 0.08).mean(),
                green.mean(),
                green.std(),
                shadow.mean(),
                (shadow > 0.15).mean(),
                jump.mean(),
                jump.mean(0).max(),
                jump.max(1).mean(),
                jump.std(0).mean(),
                mag(z[:, :4].mean((0, 1)) - z[:, -4:].mean((0, 1))),
                mag(z[:, :4].mean(1) - z[:, -4:].mean(1)).mean(),
            ]
        )
    for z in [seam[:, :6], seam[:, 11:16], section, end[:, -6:]]:
        base.extend([*z.mean((0, 1)), *z.std((0, 1))])
    return np.array(base, dtype=np.float32)


def canopy_extension(main, part, rgb, offset, lines, g):
    """Complete the clipped end of an already attached strip across foliage.
    The original eave and the far side supply the two bearings. The existing
    join stays in place, even if the missing corner is under a tree.
    """
    ring = np.asarray(part.exterior.coords[:-1])
    if len(ring) != 4 or main.interiors:
        return
    for seq in [ring, ring[::-1]]:
        for i in range(4):
            joint, anchor, corner, tip = np.roll(seq, -i, axis=0)
            u = unit(tip - corner)
            normal = unit(anchor - corner)
            if abs(u @ normal) > 0.12 or (tip - corner) @ u * g < 3:
                continue
            if unit(joint - anchor) @ u < 0.99 or abs(normal @ unit(joint - tip)) > 0.97:
                continue
            from shapely.geometry import LineString

            if LineString([joint, anchor]).difference(main.boundary).length > 1.0e-6:
                continue
            support = edge_support(lines, np.array([joint, anchor, corner, tip]), g)
            if support[0] < 0.5 or support[2] < 0.3:
                continue
            chain = np.array(main.simplify(0.12 / g).exterior.coords[:-1])
            for end, z in zip(chain, np.roll(chain, -1, axis=0), strict=True):
                side = unit(z - end)
                if abs(normal @ side) < 0.985 or mag(end - z) * g < 3:
                    continue
                across = unit(joint - anchor)[::-1] * [1, -1]
                base = end if abs((end - anchor) @ across) < abs((z - anchor) @ across) else z
                if abs((base - anchor) @ across) * g > 0.42 or (base - joint) @ u * g < 1:
                    continue
                dist = (base - tip) @ u
                if not 1 < dist * g < min(8, mag(corner - tip) * g):
                    continue
                x = main.exterior.coords
                stop = np.array(min(x, key=lambda a: mag(np.array(a) - base)))
                length, back = np.linalg.solve(np.stack([u, -side], axis=1), stop - tip)
                if not 0.7 < abs(back) * g < 4.6 or not 0.6 < length * g < 8:
                    continue
                cap = tip + u * length
                # Confirm foliage beyond the observed line, plus roof material
                # continuing across the old diagonal before it disappears.
                near = tip + (joint - tip) * np.linspace(0.15, 0.85, 12)[:, None]
                far = cap + (stop - cap) * np.linspace(0.15, 0.85, 12)[:, None]
                slab = near[:, None] + (far - near)[:, None] * np.linspace(0.04, 0.98, 32)[:, None]
                if not in_frame(slab + offset, rgb):
                    continue
                samples = sample(rgb, (slab + offset)[None])[0]
                green = samples[:, :, 1] - samples[:, :, [0, 2]].mean(2)
                tree = float((green[:, 16:] > 0.045).mean())
                inside = sample(
                    rgb, (near[:, None] - u * np.arange(0.25, 1.0, 0.1)[:, None] / g + offset)[None]
                )[0]
                diff = float(np.median(mag(inside.mean(1) - samples[:, :6].mean(1))))
                if tree < 0.3 or diff > 0.19:
                    continue
                patch = Polygon([anchor, corner, cap, stop, joint])
                if (
                    not patch.is_valid
                    or patch.intersection(main).area > 1.0e-6
                    or part.difference(patch).area > 1.0e-6
                ):
                    continue
                full = patch.union(main)
                if full.geom_type != "Polygon" or full.interiors:
                    continue
                return patch, dict(
                    tree=tree,
                    contrast=diff,
                    extension=float(length * g),
                    tip=tip.tolist(),
                    corner=cap.tolist(),
                    eaveSupport=support[2],
                )


def in_frame(pts, rgb):
    return np.min(pts) > 0 and np.all(pts < np.array(rgb.shape[:2][::-1]) - 1)


def coupled_surfaces(seed, block, lines, rgb, offset, g):
    """Reconstruct a clipped centre between an aligned block and a crossing wing.
    Require a second measured return, an outer eave straddling the join and a
    matching end on the far side. All four polygons share exact vertices.
    """
    if seed.interiors or len(seed.exterior.coords) != 5:
        return
    pts = np.array(seed.exterior.coords[:-1])
    a, b, c, d = np.array(block[:4])
    v = unit(c - b)
    if (pts.mean(0) - (b + c) / 2) @ v > 0:
        v = -v
    u = v[::-1] * [1, -1]
    if (pts.mean(0) - b) @ u < 0:
        u = -u
    basis = np.stack([u, v])
    q = pts @ basis.T * g
    x, y = q.min(0)
    r, t = q.max(0)
    width = r - x
    height = t - y
    rails = parallel_runs(lines, np.zeros(2), u, v, g)
    posts = parallel_runs(lines, np.zeros(2), v, u, g)
    left = (b @ u) * g
    top, bottom = np.sort(np.array([b, c]) @ v * g)
    if not (1.25 * height < bottom - top < 2.8 * height and 0.4 * width < x - left < 2 * width):
        return
    outside = strongest_run(rails, left, x, bottom - 0.55, bottom + 0.55, bottom)
    seam = strongest_run(posts, y, t, x - 0.75, x + 0.75, x)
    head = strongest_run(rails, x, r, y - 0.7, y + 0.85, y)
    if (
        not outside
        or not seam
        or not head
        or outside[2] < 0.65 * (x - left)
        or seam[2] < 0.65 * height
        or head[2] < 0.44 * width
    ):
        return
    bottom = outside[1]
    mid = seam[1]
    start = head[1]
    # The far eave crosses the side of the seed. The left-hand support must
    # be visible below the large plane before it turns under the canopy.
    spans = [
        h
        for h in rails
        if h[0] < mid - 1
        and h[1] > mid + 1
        and bottom + 1.35 < h[2] < bottom + 7
        and h[1] - h[0] > 0.75 * width
    ]
    if not spans:
        return
    x0, x1, front = max(spans, key=lambda z: z[1] - z[0])
    turns = [
        h
        for h in posts
        if left + 0.8 < h[2] < mid - 0.7
        and abs(h[2] - x0) < 1.35
        and abs(h[0] - bottom) < 0.65
        and h[1] > bottom + 1.4
    ]
    if not turns:
        return
    lower_left = max(turns, key=lambda z: z[1] - z[0])[2]
    right = [
        h
        for h in posts
        if r + 0.65 < h[2] < r + width
        and abs(h[0] - t) < 1.3
        and h[1] > bottom + 0.3
        and h[1] - h[0] > 0.75 * height
    ]
    if not right:
        return
    ymin, ymax, east = max(right, key=lambda z: (z[1] - z[0], z[2]))
    heel = strongest_run(rails, mid, r, bottom + 0.65, front - 1, ymax)
    if not heel or heel[2] < 0.35 * width:
        return
    ledge = heel[1]

    # Find the colour transition across the central surface, ignoring
    # isolated panel boundaries and short highlights inside the roof.
    def point(i, j):
        return np.array([i, j]) @ basis / g

    def change(low, high, start, end, swap=False):
        a = np.linspace(low, high, 31)
        z = np.linspace(start, end, 33)
        grid = np.stack(np.meshgrid(a, z), axis=2)
        if swap:
            grid = grid[:, :, ::-1]
        if not in_frame(grid @ basis / g + offset, rgb):
            return
        pix = sample(rgb, (grid @ basis / g + offset)[None])[0]
        d = pix[3:] - pix[:-3]
        contrast = mag(d.mean(1))
        k = np.argmax(contrast)
        if contrast[k] < 0.095:
            return
        return (z[k] + z[k + 3]) / 2

    end = change(start + 0.25, t - 0.3, r - 0.9, r + 0.65, True)
    cross = change(mid + 0.25, r - 0.5, t - 0.6, t + 1.2)
    if end is None or cross is None:
        return
    upper = change(end + 0.2, east - 0.25, ymin - 1.5, ymin + 0.6)
    if upper is None:
        return
    # Require the visible metal cover to turn against the smaller translucent bay.
    if not (
        left < lower_left < mid < x1 < end < east
        and top < start < upper < cross < bottom < ledge < front
    ):
        return
    # A return near the last visible span bounds the estimate underneath leaves.
    ends = [k for k in posts if abs(k[2] - x1) < 1.25 and k[0] < ledge and abs(k[1] - ledge) < 0.75]
    # Under canopy, prefer the end of the adjoining seam to the last visible
    # leaf-side pixel of the outer line. Do not extrapolate across an entire bay.
    lower_end = (
        min(ends, key=lambda h: abs(h[2] - x1))[2] if ends else max(x1, min(x1 + 0.9, heel[4]))
    )
    inset = change(bottom + 0.12, ledge - 0.12, mid - 2.0, mid + 0.4, True)
    inset = mid if inset is None or not lower_left < inset <= mid else inset
    if not mid < lower_end < end:
        return

    def quad(*pts):
        return Polygon([point(i, j) for i, j in pts])

    core = quad((mid, start), (end, start), (end, upper), (end, cross), (mid, cross))
    side = quad(
        (left, top),
        (mid, top),
        (mid, start),
        (mid, cross),
        (mid, bottom),
        (inset, bottom),
        (lower_left, bottom),
        (left, bottom),
    )
    continuation = quad(
        (mid, cross),
        (end, cross),
        (end, upper),
        (east, upper),
        (east, ledge),
        (lower_end, ledge),
        (inset, ledge),
        (inset, bottom),
        (mid, bottom),
    )
    apron = quad(
        (lower_left, bottom),
        (inset, bottom),
        (inset, ledge),
        (lower_end, ledge),
        (lower_end, front),
        (lower_left, front),
    )
    surfaces = [core, side, continuation, apron]
    for piece in surfaces:
        if not (piece.is_valid and in_frame(np.array(piece.exterior.coords) + offset, rgb)):
            return
    if core.intersection(seed).area < 0.7 * seed.area:
        return
    return surfaces, dict(
        inferred=[point(mid, top).tolist(), point(lower_end, front).tolist()],
        blockWidth=float(mid - left),
        frontSpan=float(x1 - x0),
        farReturn=float(ymax - ymin),
        lowerReturn=bool(ends),
        topSupport=float(head[2] / width),
    )


def _canopy_coverage(rgb, quad, g):
    """Excess green and texture in the cut, and foliage around the projected corner."""
    a, tip, b, inner = quad
    u = np.linspace(0.04, 0.96, 35)
    area = inner + (b - inner) * u[None, :, None] + (a - inner) * u[:, None, None]
    dx, dy = np.mgrid[-0.75:0.751:0.1, -0.75:0.751:0.1]
    corner = tip + np.stack([dx, dy], axis=2) / g
    if not in_frame(corner, rgb):
        return

    def leaf_fraction(pixels):
        light = pixels.mean(2)
        green = pixels[:, :, 1] - pixels[:, :, [0, 2]].mean(2)
        return float(((green > 0.045) & (green > 0.12 * (light + 0.05))).mean())

    patch = sample(rgb, area[None])[0]
    centre = sample(rgb, corner[None])[0]
    intensity = patch.mean(2)
    texture = float(np.mean([np.abs(np.diff(intensity, axis=i)).mean() for i in (0, 1)]))
    return leaf_fraction(patch), leaf_fraction(centre), texture


def _continues(lines, start, tip, g):
    """Does the same physical edge run both into and beyond this cut?"""
    axis = unit(tip - start)
    runs = parallel_runs(lines, start, axis, axis[::-1] * [1, -1], g)
    across = runs[(runs[:, 0] < -0.85) & (abs(runs[:, 2]) < 0.40)]
    return bool(np.max(across[:, 1], initial=0) >= max(0.6, 0.35 * mag(tip - start) * g))


def _continuous_material(rgb, quad, g):
    """Both old cuts should have roof material on either side when partly visible."""
    a, _, b, inner = quad
    for edge, forward in ((a, b - inner), (b, a - inner)):
        points = inner + (edge - inner) * np.linspace(0.15, 0.80, 13)[:, None]
        offsets = unit(forward) * np.linspace(0.20, 0.50, 4)[:, None] / g
        strip = points[:, None] + np.vstack([-offsets, offsets])
        if not in_frame(strip, rgb):
            return False
        px = sample(rgb, strip[None])[0]
        outside, inside = px[:, 4:].mean(1), px[:, :4].mean(1)
        if np.median(mag(outside - inside)) > 0.13 or np.median(inside.mean(1)) < 0.18:
            return False
    return True


def occluded_corners(roof, rgb, g, lines=None):
    """Project two observed eaves through canopy, in native image coordinates.

    Return proposed footprint patches separately from all measured surfaces.
    A weaker hypothesis needs an independent projection at the other end of
    the very same observed eave. It never triggers another projection.
    """
    if (
        roof.geom_type != "Polygon"
        or roof.is_empty
        or not roof.is_valid
        or roof.interiors
        or not np.isfinite(g)
        or g <= 0
    ):
        return []
    options = proposals(rgb, roof, g, corners_only=True)
    if not options:
        return []
    if lines is None:
        lines = segments(rgb, g)
    pts = np.asarray(roof.exterior.coords[:-1])
    if not roof.exterior.is_ccw:
        pts = pts[::-1]
    candidates = []
    for patch in options:
        if len(patch.points) != 4:
            continue
        # Order in the original ring is prev, a, inner, b, next.
        a, tip, b, inner = patch.points
        i = int(np.argmin(mag(pts - a)))
        prev, end = pts[i - 1], pts[(i + 3) % len(pts)]
        u, v = a - prev, b - end
        reaches = mag(np.stack([tip - a, tip - b])) * g
        lengths = mag(np.stack([u, v])) * g
        if abs(unit(u) @ unit(v)) > 0.12 or np.any(lengths < np.maximum(3.0, reaches)):
            continue
        # Avoid turning a genuine angled inset into a square.
        if mag(inner - (a + b - tip)) * g > 0.35:
            continue
        s0, _, _, s1, _ = edge_support(lines, np.array([prev, a, inner, b, end]), g)
        crosses = [_continues(lines, a, tip, g), _continues(lines, b, tip, g)]
        if not all(s >= 0.55 or crossing for s, crossing in zip((s0, s1), crosses, strict=True)):
            continue
        # A visible inset can be a pixel or two away from the projected
        # outline. Expand only the veto band, never the supporting eaves.
        r0, r1, _ = edge_support(lines, np.array([a, inner, b]), g, tolerance_m=0.40 + 2 * g)
        if max(r0, r1) >= 0.8 or min(r0, r1) >= 0.5:
            continue
        coverage = _canopy_coverage(rgb, patch.points, g)
        if not coverage:
            continue
        leaves, at_tip, texture = coverage
        # Often only the tip is obscured. A visible run past each cut is
        # stronger evidence than classifying the whole missing patch as foliage.
        through = all(crosses) or (any(crosses) and _continuous_material(rgb, patch.points, g))
        if through:
            if at_tip < 0.15:
                continue
        elif at_tip < 0.30 or leaves < 0.25 or texture < 0.02:
            continue
        strong = (through or leaves >= 0.6) and max(r0, r1) <= 0.2
        candidates.append(
            dict(
                ring=patch.points.tolist(),
                inferred=tip.tolist(),
                area=Polygon(patch.points).area * g * g,
                reach=reaches.tolist(),
                support=[s0, s1],
                returns=[r0, r1],
                canopy=leaves,
                tipCanopy=at_tip,
                crossing=crosses,
                continuous=through,
                texture=texture,
                status="projected" if strong else "alternative",
                edges={
                    int((i - 1) % len(pts)): reaches[0] / lengths[0],
                    int((i + 2) % len(pts)): reaches[1] / lengths[1],
                },
            )
        )
    # Never extrapolate farther at the two ends together than the original eave.
    boundary = {}
    for c in candidates:
        if c["status"] == "projected":
            for key, reach in c["edges"].items():
                boundary[key] = boundary.get(key, 0) + reach
    if any(x > 1 for x in boundary.values()):
        return []
    result = []
    for c in candidates:
        edges = c.pop("edges")
        if c["status"] == "alternative" and not any(
            edge in boundary and boundary[edge] + reach <= 1 for edge, reach in edges.items()
        ):
            continue
        result.append(c)
    for i, a in enumerate(result):
        for b in result[:i]:
            if Polygon(a["ring"]).intersection(Polygon(b["ring"])).area > 1e-6:
                return []
    return result
