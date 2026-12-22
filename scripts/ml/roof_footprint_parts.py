"""Identify attached roof surfaces without dissolving their internal boundaries."""

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import snap

from .roof_level_support import edge_support, mag, photo_features
from .roof_missing_wings import Patch, unit
from .roof_wing_continuity import continuity


def contact_order(corners, main, g):
    """Use the side with most contact as the join. Keep the attachment last."""
    contact = main.buffer(0.25 / g)
    sides = [
        LineString([a, b]).intersection(contact).length
        for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True)
    ]
    j = int(np.argmax(sides))
    return np.roll(corners, -1 - j, axis=0), sides[j] * g


def describe(rgb, g, strips, lines):
    """Strips have inner left, outer left, outer right and inner right corners."""
    strips = np.asarray(strips, dtype=float)
    sides = []
    for pts in strips:
        side, end, far, join = edge_support(lines, pts, g)
        sides.append(
            [
                join,
                end,
                min(side, far),
                max(side, far),
                end - join,
                min(end, side, far),
                max(end, side, far),
                np.mean([end, side, far]),
            ]
        )
    patches = [Patch("wing", z, None) for z in strips]
    return np.column_stack(
        [photo_features(rgb, g, patches), continuity(rgb, g, strips), sides]
    ).astype("f4")


def parallel_runs(lines, origin, u, v, g):
    uv = (lines - origin) @ np.stack([u, v], axis=1) * g
    d = abs(uv[:, 0] - uv[:, 1])
    a = uv[(d[:, 1] < 0.085 * d[:, 0]) & (d[:, 0] > 1.2)]
    return np.column_stack([a[:, :, 0].min(1), a[:, :, 0].max(1), a[:, :, 1].mean(1)])


def strongest_run(rails, lo, hi, low, high, preferred):
    """Use non-overlapping observed lengths, so repeated detections cannot win."""
    best = None
    for _, _, y in rails[(rails[:, 2] >= low) & (rails[:, 2] <= high)]:
        spans = rails[abs(rails[:, 2] - y) < 0.21, :2].clip(lo, hi)
        spans = spans[np.diff(spans, axis=1).ravel() > 0.2]
        if not len(spans):
            continue
        total = 0.0
        stop = lo
        for a, b in sorted(spans.tolist()):
            total += max(0, b - max(stop, a))
            stop = max(stop, b)
        score = total - 0.35 * abs(y - preferred)
        if not best or score > best[0]:
            best = (score, y, total, spans[:, 0].min(), spans[:, 1].max())
    return best


def step_candidates(p, lines, g, basis):
    """Recover an interrupted outer eave while retaining an internal gutter.

    In local coordinates the contour steps outward from the short side.
    One run must continue across the step, the other must mark its far edge.
    """
    if p.interiors or basis is None:
        return
    simple = p.simplify(0.26 / g)
    pts = np.array(simple.exterior.coords[:-1])
    if len(pts) < 6:
        return
    for seq in (pts, pts[::-1]):
        for i in range(len(seq)):
            q = np.roll(seq, -i, axis=0)
            a, b, c, d = q[:4]
            along = unit(b - a)
            j = np.argmax(abs(basis @ along))
            u = basis[j] * np.sign(basis[j] @ along)
            v = basis[1 - j] * np.sign(basis[1 - j] @ (a - q[-1]))
            if min(u @ along, u @ unit(d - c), v @ unit(a - q[-1]), v @ unit(d - q[4])) < 0.97:
                continue
            end, depth, shift, outer, total = (
                (b - a) @ u * g,
                (c - b) @ v * g,
                (c - b) @ u * g,
                (d - a) @ v * g,
                (d - a) @ u * g,
            )
            if not (
                1.6 < end < 10
                and 0.75 < depth < 4.6
                and 0.2 < shift < depth * 1.1
                and 5 < total < 26
                and total - end - shift > 2.5
            ):
                continue
            rails = parallel_runs(lines, a, u, v, g)
            front = strongest_run(rails, 0, total, outer - 0.55, outer + 0.55, outer)
            if front is None or front[2] < 0.38 * total or front[4] < end + shift + 1:
                continue
            gutter = strongest_run(rails, 0, total, -0.4, front[1] - 0.75, 0.0)
            if (
                not gutter
                or gutter[2] < 0.42 * total
                or gutter[3] > end - 0.65
                or gutter[4] < end + shift + 1
            ):
                continue
            # The visible seam can terminate before a narrow side projection.
            # Keep the supported outer return. Do not continue into the next bay.
            lip = front[1]
            seam = gutter[1]
            left = max(0.0, min(gutter[3], front[3]) - 0.25)
            if left > 0.55 * end:
                continue

            def at(x, y, a=a, u=u, v=v):
                return a + (x * u + y * v) / g

            # Keep both ends on the original side lines.
            def point_on_eave(base, neighbour, height, a=a, v=v):
                diff = neighbour - base
                return base + diff * ((height / g - (base - a) @ v) / (diff @ v))

            near = point_on_eave(a, q[-1], seam)
            far = point_on_eave(d, q[4], seam)
            outer_far = point_on_eave(d, q[4], lip)
            start = at(left, seam) if left > 0.4 else near
            rect = np.array([start, at(left, lip), outer_far, far])
            primary = Polygon([near, start, far, *q[4:]]).simplify(1e-6)
            if not primary.is_valid or not Polygon(rect).is_valid:
                continue
            out = primary.union(Polygon(rect))
            if out.geom_type != "Polygon" or out.interiors:
                continue
            if (
                p.difference(out).area * g * g > 1
                or not 1.5 < out.difference(p).area * g * g < 0.25 * p.area * g * g
            ):
                continue
            yield dict(
                mode="step",
                main=primary,
                strip=rect,
                contact=float(mag(start - far) * g),
                evidence=[float(front[2] / total), float(gutter[2] / total)],
            )


def panels(p, detected, g):
    for panel in detected:
        if not panel["display"]:
            continue
        box = np.array(panel["points"])
        part = Polygon(box)
        if not part.is_valid or p.intersection(part).area * g * g > 0.01:
            continue
        strip, contact = contact_order(box, p, g)
        if contact > 1.5 and min(panel["support"]) >= 0.65:
            yield dict(
                mode="panel", main=p, strip=strip, contact=float(contact), evidence=panel["support"]
            )


def adjoining_blocks(p, lines, g, basis):
    """On a clipped small roof, require a seam, a far eave and a return.
    Never use the span to the next building as the extension depth.
    """
    if p.interiors or basis is None or p.area * g * g > 70:
        return
    pts = np.array(p.exterior.coords[:-1])
    if len(pts) != 4:
        return
    if not p.exterior.is_ccw:
        pts = pts[::-1]
    for i in range(4):
        a, b = np.roll(pts, -i, axis=0)[:2]
        span = mag(b - a) * g
        if not 2.5 < span < 6:
            continue
        along = unit(b - a)
        j = np.argmax(abs(basis @ along))
        u = basis[j] * np.sign(basis[j] @ along)
        if u @ along < 0.99:
            continue
        v = u[::-1] * [1, -1]
        runs = parallel_runs(lines, a, u, v, g)
        seam = strongest_run(runs, 0, span, -0.15, 0.65, 0.0)
        if not seam or seam[2] < span * 0.65:
            continue
        # A longer outer line can extend beyond the small box at either end.
        for lo, hi, y in runs:
            if not (
                2.5 < y < 12
                and -1.2 * span < lo < 0.4
                and span - 0.4 < hi < span * 2.2
                and hi - lo > 1.25 * span
            ):
                continue
            if max(0, lo) + max(0, span - hi) > 0.48:
                continue
            start, end = min(0.0, lo), max(span, hi)
            base = unit(b - a) / max(0.99, along @ u)
            rect = np.array(
                [
                    a + base * start / g,
                    a + (start * u + y * v) / g,
                    a + (end * u + y * v) / g,
                    a + base * end / g,
                ]
            )
            support = edge_support(lines, rect, g)
            if max(support[0], support[2]) < 0.65 or support[1] < 0.85:
                continue
            # Construct a common boundary explicitly, including both existing corners.
            if not Polygon(rect).is_valid:
                continue
            outside = Polygon([*rect, b, a])
            if not outside.is_valid or p.intersection(outside).area > 1.0e-6:
                continue
            yield dict(
                mode="block",
                main=p,
                strip=rect,
                part=outside,
                contact=float(span),
                evidence=support,
            )


def candidate_parts(p, detected, lines, g):
    from .roof_level_support import axes

    if detected:
        # Preserve decisions to withhold uncertain panels.
        yield from panels(p, detected, g)
        return
    basis = axes(lines, p.bounds)
    yield from step_candidates(p, lines, g, basis)
    yield from adjoining_blocks(p, lines, g, basis)
    yield from eave_candidates(p, lines, g)


def disposition(mode, member, split, attachment, previous_share, model):
    """Association and height are distinct. Never dissolve a possible seam."""
    confident = split >= model["splitFloor"]
    if mode == "panel":
        # Already drawn in the last run. Don't silently erase a measured cover.
        return "separate" if confident and member >= 0.5 else "retained for review"
    if mode == "step":
        # A majority of the bay was already traced. The step search has to find
        # both the outside eave and a gutter across the break.
        if previous_share >= 0.5 and member >= 0.5:
            return "separate" if confident else "height unresolved"
    if attachment >= model["attachFloor"] and confident:
        return "review"
    return "withhold"


def preserve_strip(p, main, part):
    """Move the principal eave to the observed gutter. Where the outer
    attachment is uncertain, keep only its previously drawn portion.
    """
    missing = p.difference(main)
    candidates = [
        q
        for q in getattr(missing, "geoms", [missing])
        if q.area and q.intersection(part).area > 0.9 * q.area
    ]
    if len(candidates) != 1:
        return
    old = candidates[0]
    whole = p.union(main)
    primary = snap(whole.difference(old), old, 1.0e-7)
    if primary.geom_type != "Polygon" or not primary.is_valid or primary.interiors:
        return
    if primary.intersection(old).area > 1.0e-6 or old.interiors:
        return
    if primary.boundary.intersection(old.boundary).length < 1:
        return
    if primary.union(old).symmetric_difference(whole).area > 1.0e-6:
        return
    return primary, old


def route(p, detected, rgb, offset, g, model, heads, infer, *, trial=False):
    from .roof_level_support import segments

    lines = segments(rgb, g)
    options = []
    for row in candidate_parts(p, detected, lines - offset, g):
        pts = row["strip"] + offset
        if (pts < 1).any() or (pts >= np.array(rgb.shape[:2][::-1]) - 1).any():
            continue
        main = row["main"]
        roof = snap(row.get("part", Polygon(row["strip"])), main, 1.0e-7)
        if not main.is_valid or not roof.is_valid or roof.intersection(main).area > 1.0e-6:
            continue
        union = roof.union(main)
        if union.geom_type != "Polygon" or not union.is_valid or union.interiors:
            continue
        if main.boundary.intersection(roof.boundary).length * g < 1:
            continue
        options.append(
            dict(
                mode=row["mode"],
                evidence=row["evidence"],
                contact=row["contact"],
                main=list(main.exterior.coords),
                part=list(roof.exterior.coords),
                priorShare=roof.intersection(p).area / roof.area,
                sample=pts,
            )
        )
    result = dict(main=list(p.exterior.coords), parts=[], options=options, decision="unchanged")
    if options:
        x = describe(rgb, g, [o.pop("sample") for o in options], lines)
        if not np.isfinite(x).all():
            raise ValueError("Invalid features")
        a, b, c = (infer(x, h) for h in heads)
        for o, m, s, t in zip(options, a, b, c, strict=True):
            decision = disposition(o["mode"], m, s, t, o["priorShare"], model)
            if trial and decision == "review":
                decision = "separate"
            o.update(member=float(m), split=float(s), attachment=float(t), decision=decision)
        ok = [o for o in options if o["decision"] not in ("withhold", "review")]
        if len(ok) == 1:
            o = ok[0]
            if o["decision"] == "height unresolved":
                pair = preserve_strip(p, Polygon(o["main"]), Polygon(o["part"]))
                if not pair:
                    result["decision"] = "withhold"
                    return result
                m, part = pair
                result.update(
                    main=list(m.exterior.coords),
                    parts=[list(part.exterior.coords)],
                    decision=o["decision"],
                    mode=o["mode"],
                )
            else:
                result.update(
                    main=o["main"], parts=[o["part"]], decision=o["decision"], mode=o["mode"]
                )
        else:
            result["decision"] = "withhold"
    return result


def eave_candidates(p, lines, g):
    """Look beyond a measured join for an outer eave ending at two returns.
    A missing return is allowed only at a pre-existing roof corner.
    """
    if p.interiors:
        return
    pts = np.array(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        pts = pts[::-1]
    for i, a in enumerate(pts):
        b = pts[(i + 1) % len(pts)]
        width = float(mag(b - a) * g)
        if not 2.2 < width < 34:
            continue
        u = unit(b - a)
        v = u[::-1] * [1, -1]
        edges = parallel_runs(lines, a, u, v, g)
        sides = parallel_runs(lines, a, v, u, g)
        seen = set()
        for x, y, d in edges:
            if not (1.2 < d < 11 and -0.45 <= x < y <= width + 0.45 and y - x > 2):
                continue
            close = sides[(sides[:, 0] < 0.55) & (sides[:, 1] > d - 0.55)]

            def meet(pos, end, close=close, width=width):
                if len(close):
                    best = close[np.argmin(abs(close[:, 2] - pos)), 2]
                    if abs(pos - best) < 0.65:
                        return np.clip(best, 0, width)
                if abs(pos - end) < 0.5:
                    return end

            left, right = meet(x, 0), meet(y, width)
            if left is None or right is None or right - left < 2:
                continue
            key = tuple(round(t * 3) for t in (left, right, d))
            if key in seen:
                continue
            seen.add(key)
            start = a if left < 0.15 else a + left * u / g
            end = b if right > width - 0.15 else a + right * u / g
            rect = np.array([start, start + v * d / g, end + v * d / g, end])
            e = edge_support(lines, rect, g)
            if min(e[1], e[3]) < 0.55 or max(e[0], e[2]) < 0.6 or sum(e) < 2.5:
                continue
            part = Polygon(rect)
            if part.area > 0.8 * p.area or part.intersection(p).area > 1.0e-6:
                continue
            # Insert the two collinear join points into the shell. GEOS can
            # otherwise leave a hairline gap from floating point roundoff.
            main = Polygon(np.vstack([a, start, end, np.roll(pts, -i, axis=0)[1:]]))
            if not main.is_valid or main.symmetric_difference(p).area > 1.0e-6:
                continue
            yield dict(
                mode="eave", main=main, strip=rect, contact=float(mag(end - start) * g), evidence=e
            )
