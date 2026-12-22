"""Find directed eave runs in the full image, including along a clipped wing."""

from dataclasses import dataclass
from itertools import combinations, pairwise

import numpy as np
from shapely.geometry import Polygon

from .roof_association import in_frame
from .roof_canopy import greenery
from .roof_interior_valleys import logits
from .roof_level_support import axes, mag, sample, segments
from .roof_missing_wings import unit


def features(rgb, g, lines, inside):
    """Appearance of both sides of an edge. The direction along it is arbitrary.

    Samples in metres. Near and far strips let the model distinguish a
    gutter from a shadow, a garden path, or a ridge between similar planes.
    """
    along = np.linspace(0.06, 0.94, 13)
    xy = lines[:, 0, None] + along[:, None] * (lines[:, 1] - lines[:, 0])[:, None]
    across = np.array([0.10, 0.24, 0.39, 0.58, 0.84, 1.22, 1.75, 2.45, 3.10])
    side = np.r_[-across[::-1], 0, across]
    z = sample(rgb, xy[:, :, None] + inside[:, None, None] * (side / g)[:, None])
    a, b = z[:, :, 10:], z[:, :, :9][:, :, ::-1]
    out = []

    def row(t):
        out.extend([t.mean(1), t.std(1)])

    for d in [a, b]:
        for x in [d[:, :, :3], d[:, :, 3:6], d[:, :, 6:]]:
            lum = x.mean(-1)
            mu = x.mean((1, 2))
            out.extend(
                [
                    mu,
                    mu / (0.10 + mu.mean(-1, keepdims=True)),
                    greenery(x).mean((1, 2)),
                    lum.std((1, 2)),
                    (lum < 0.23).mean((1, 2)),
                    np.abs(np.diff(lum, axis=1)).mean((1, 2)),
                ]
            )
        row(mag(d[:, :, :2].mean(2) - d[:, :, 4:8].mean(2)))
        row(mag(d[:, :, 2:5].mean(2) - d[:, :, 6:].mean(2)))
    for near, far in [(0, 1), (1, 3), (3, 6), (6, 9)]:
        delta = a[:, :, near:far].mean(2) - b[:, :, near:far].mean(2)
        strength = mag(delta)
        row(strength)
        out.extend(
            [
                mag(delta.mean(1)),
                (strength > 0.16).mean(1),
                delta.mean((1, 2)),
                np.abs(delta.mean((1, 2))),
            ]
        )
    profile = mag(z[:, :, 2:] - z[:, :, :-2]).mean(1)
    out.extend(
        [
            profile,
            profile[:, 8] - profile.max(1),
            z[:, :, 9].mean((1, 2)) - (a[:, :, 2:4] + b[:, :, 2:4]).mean((1, 2, 3)) * 0.5,
        ]
    )
    result = np.column_stack(out).astype("f4")
    if not np.isfinite(result).all():
        raise ValueError("Invalid image samples")
    return result


def support(rgb, g, lines, inside, head):
    if not len(lines):
        return np.empty(0)
    return 1 / (1 + np.exp(-logits(features(rgb, g, lines, inside), head)))


@dataclass
class Run:
    left: float
    right: float
    at: float
    score: float

    @property
    def length(self):
        return self.right - self.left


def rails(lines, prob, axis):
    x = lines[:, :, axis]
    y = lines[:, :, 1 - axis]
    keep = np.abs(y[:, 1] - y[:, 0]) < 0.15 * np.abs(x[:, 1] - x[:, 0])
    return [
        Run(float(a), float(b), float(c), float(s))
        for (a, b), c, s in zip(np.sort(x[keep], axis=1), y[keep].mean(1), prob[keep], strict=True)
    ]


def interval(rows, lo, hi):
    end = lo
    total = 0.0
    for r in sorted(rows, key=lambda v: v.left):
        total += max(0.0, min(hi, r.right) - max(end, r.left))
        end = max(end, r.right)
    return total


def locate_turn(rgb, g, base, basis, left, right):
    """Locate the short perpendicular join in the gap between detected runs."""
    middle = (left.right + right.left) / 2
    if right.left < left.right:
        return middle, 0.0
    # Ignore adjacent parallel eaves at both ends of the short return.
    y = np.linspace(left.at, right.at, 19)[3:-3]
    x = np.linspace(left.right - 0.12, right.left + 0.12, 41)
    probe = base + (x[None, :, None] * basis[0] + y[:, None, None] * basis[1]) / g
    delta = sample(rgb, probe + basis[0]) - sample(rgb, probe - basis[0])
    strength = mag(delta.mean(0))
    peak = strength.argmax()
    if strength[peak] < 0.12 or strength[peak] < 0.7 * mag(delta).mean(0)[peak]:
        return middle, 0.0
    return float(x[peak]), float(strength[peak])


def ordered_steps(q, rows, limit, rgb, g, base, basis):
    """Replace a sloping shortcut only if parallel eaves cross it both ways."""
    width = q[1, 0]
    if width < 5.5 or abs(q[-1, 0]) > 0.20 * q[-1, 1] or abs(q[2, 0] - width) > 0.20 * q[2, 1]:
        return
    possible = sorted(
        [
            r
            for r in rows
            if -0.6 < r.left
            and r.right < width + 0.6
            and -min(0.40 * width, 4.0) < r.at < min(4.0, q[-1, 1] - 0.6)
            and r.score > 0.30
        ],
        key=lambda r: r.left,
    )
    # Compare sequences without allowing overlapping detections to count twice.
    if len(possible) > 16:
        return
    best = None
    for count in range(3, min(6, len(possible)) + 1):
        for group in combinations(possible, count):
            if group[0].left > 1.2 or width - group[-1].right > 1.2:
                continue
            full_support = (
                min(r.score for r in group) >= limit and interval(group, 0, width) >= 0.83 * width
            )
            # A weak end run can come from a nearby house. Require one
            # additional step and keep the change close to the old edge.
            if not full_support and (
                count < 4 or width < 8 or max(abs(r.at) for r in group) > 0.25 * width
            ):
                continue
            floor = 0.3 if full_support else 0.5
            if min(group[0].at, group[-1].at) > -floor or max(group[0].at, group[-1].at) < floor:
                continue
            if sum(r.score >= limit for r in group) < 2:
                continue
            direction = np.sign(group[-1].at - group[0].at)
            if any(
                not (
                    0.30 < direction * (r.at - prev.at) < 3.6 and -0.32 < r.left - prev.right < 2.6
                )
                for prev, r in pairwise(group)
            ):
                continue
            if sum(r.length for r in group) < 0.60 * width:
                continue
            value = sum(r.score * r.length for r in group)
            if best is None or value > best[0]:
                best = value, group, full_support
    if best is None:
        return
    _, chain, visible = best
    a = q[-1, 0] * chain[0].at / q[-1, 1]
    b = width + (q[2, 0] - width) * chain[-1].at / q[2, 1]
    section = [[a, chain[0].at]]
    turns = []
    for left, right in pairwise(chain):
        x, edge = locate_turn(rgb, g, base, basis, left, right)
        turns.append(edge)
        section.extend([[x, left.at], [x, right.at]])
    if not visible and not all(turns):
        return
    section.append([b, chain[-1].at])
    return np.vstack([section, q[2:]]), dict(
        route="steps",
        runs=len(chain),
        strength=[r.score for r in chain],
        turns=turns,
        visible=visible,
    )


def same_eave(q, rows, limit):
    """A clipped side can have both ends still visible, separated by a tree.

    Keep ordinary right-angle recesses. Require a taper into canopy plus
    observed eave evidence. Two aligned endpoints constrain the continuation
    more tightly than a single exposed tip.
    """
    if len(q) < 7 or q[1, 0] < 1.6 or q[2, 0] - q[1, 0] < 0.10 or q[2, 1] < 0.10:
        return
    for k in range(4, min(12, len(q) - 1)):
        if q[k, 1] > 0.24:
            continue
        if q[k, 0] < q[1, 0] + 1.5 or q[k, 0] - q[1, 0] > max(12.0, 2 * q[1, 0]):
            return
        if abs(q[k, 1]) > 0.2 or abs(q[k + 1, 1]) > 0.3 or q[k + 1, 0] - q[k, 0] < 0.25:
            return
        inset = q[2:k]
        if (
            np.abs(inset[:, 1]).max() > 5.5
            or inset[:, 1].max() < 0.65
            or (inset[:, 1] < -0.02).any()
        ):
            return
        if min(np.diff(q[1 : k + 1, 0])) < -0.3:
            return
        span = q[k + 1, 0]
        if span < 5:
            return
        on_axis = [
            r
            for r in rows
            if abs(r.at) < 0.45
            and r.right > 0.25
            and r.left < span - 0.25
            and r.score > 0.45 * limit
        ]
        if not on_axis:
            return
        # Accept a shorter run when it is a strong eave and the same
        # straight line resumes after the occluded part.
        best = max(r.score for r in on_axis)
        supported = interval(on_axis, 0, span)
        if best < 0.60 * limit or supported < min(2.0, span * 0.20):
            return
        if any(
            r.score > limit
            and 0.55 < r.at < inset[:, 1].max() + 0.25
            and r.left < q[k, 0] - 0.6
            and r.right > q[1, 0] + 0.6
            and r.length > 1.8
            for r in rows
        ):
            return
        return np.vstack([q[:2], q[k:]]), dict(
            route="bridge",
            runs=len(on_axis),
            strength=[r.score for r in on_axis],
            extension=float(q[k, 0] - q[1, 0]),
        )


def canopy_tip(q, rows, limit):
    """Continue a clear eave into a ragged return ending under a crown."""
    width = q[1, 0]
    if len(q) < 9 or width < 2.5 or abs(q[-1, 1]) < 1 or abs(q[-1, 0]) > 0.22 * abs(q[-1, 1]):
        return
    # The break must first slope into the roof then run alongside the
    # visible eave. A clean right-angle recess is never a canopy cut.
    if not (q[2, 1] > 0.45 and 0.25 < (q[2, 0] - width) / q[2, 1] < 1.25):
        return
    halfway = np.diff(q, axis=0)
    for index in range(3, min(7, len(q) - 3)):
        reach, rise = halfway[index]
        if not (reach > 1.6 and abs(rise) < 0.22 * reach):
            continue
        x, y = q[index + 1]
        if not (1.4 < y < 5.5 and 1.2 < x - width < 2 * width and q[index + 2, 0] >= x - 0.4):
            return
        if np.min(q[1 : index + 1, 1]) < -0.1 or np.max(q[: index + 1, 0]) >= x:
            return
        aligned = [
            r
            for r in rows
            if abs(r.at) < 0.5
            and r.score >= limit * 0.60
            and r.left < width + 0.45
            and r.right > width - 0.5
            and r.right < x + 0.5
        ]
        if not aligned or max(r.right for r in aligned) < width + 1.1:
            return
        if interval(aligned, 0, x) < x / 3:
            return
        if any(
            r.score >= limit and r.left < x - 0.6 and r.right > width + 0.6 and abs(r.at - y) < 0.4
            for r in rows
        ):
            return
        # Skip subpixel reversals at the join. They would make a sliver
        # where the new return overlaps the old contour.
        end = index + 1
        while end + 1 < len(q) and mag(q[end + 1] - q[end]) < 0.16:
            end += 1
        x = q[end, 0]
        return np.vstack([q[0], [x, 0], q[end:]]), dict(
            route="tip", runs=len(aligned), strength=[r.score for r in aligned], extension=x - width
        )


def cover(rgb, poly):
    from shapely import contains_xy

    x0, y0, x1, y1 = poly.bounds
    y, x = np.mgrid[y0:y1:21j, x0:x1:21j]
    keep = contains_xy(poly, x, y)
    if not keep.any():
        return 0.0, 0.0
    pixels = sample(rgb, np.stack([x, y], -1))[keep]
    leaf = greenery(pixels)
    return float(leaf.mean()), float((leaf | (pixels.mean(1) < 0.245)).mean())


def refit(p, rgb, g, params, lines=None):
    """Propose at most one complete outline. No truth, crop ID or queue required."""
    if (
        p.geom_type != "Polygon"
        or p.is_empty
        or p.interiors
        or not p.is_valid
        or not np.isfinite(g)
        or g <= 0
    ):
        return
    pts = np.array(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        pts = pts[::-1]
    if len(pts) < 4 or not in_frame(pts, rgb):
        return
    if lines is None:
        lines = segments(rgb, g)
    if not len(lines):
        return
    axis = axes(lines, p.bounds)
    if axis is None:
        return
    head, limit = params
    centre = np.array(p.centroid.coords)[0]
    lo, hi = np.array(p.bounds).reshape(2, 2)
    lines = lines[(np.abs(lines.mean(1) - (lo + hi) / 2) < (hi - lo) / 2 + 4 / g).all(1)]
    if len(lines) < 4:
        return
    normal = unit(lines[:, 1] - lines[:, 0])[:, ::-1] * [-1, 1]
    normal *= np.sign(((centre - lines.mean(1)) * normal).sum(1))[:, None]
    score = support(rgb, g, lines, normal, head)
    candidates = []

    def accept(result, base, axes):
        if result is None:
            return
        raw, reason = result
        coords = raw @ axes / g + base
        if not in_frame(coords, rgb):
            return
        poly = Polygon(coords)
        if not poly.is_valid or poly.interiors:
            return
        plus = poly.difference(p)
        minus = p.difference(poly)
        if plus.area * g * g < 0.6 or plus.area > 0.37 * p.area or minus.area > 0.16 * p.area:
            return
        route = reason["route"]
        if route in ("tip", "bridge") and minus.area * g * g > 0.01:
            return
        green, obscured = cover(rgb, minus if route == "steps" else plus)
        if route == "steps" and (
            minus.area * g * g < 1.0 or (green < 0.045 and not reason["visible"])
        ):
            return
        if route == "bridge" and green < 0.12:
            return
        if route == "tip" and (green < 0.20 or obscured < 0.45):
            return
        if route == "rotated" and (green < 0.10 or obscured < 0.30):
            return
        candidates.append((poly, dict(reason, green=green, obscured=obscured)))

    # Survey both windings, once for each direction of a broken eave.
    for points, hand in ((pts, 1), (pts[::-1], -1)):
        for i, a in enumerate(points):
            r = np.roll(points, -i, axis=0)
            u = unit(r[1] - a)
            if 6 <= len(r) <= 12 and mag(r[1] - a) * g > 10:
                # Orient the long clear side towards the top. Match the
                # group of runs in the photo, independent of input winding.
                up = axis[np.argmax(abs(axis @ u))]
                vertical = -up * np.sign(up @ u)
                horizontal = vertical[::-1] * [1, -1]
                horizontal *= np.sign(horizontal @ (centre - a))
                grid = np.stack([horizontal, vertical])
                accept(
                    turned_wing(
                        (r - centre) @ grid.T * g, (lines - centre) @ grid.T * g, score, limit
                    ),
                    centre,
                    grid,
                )
            if mag(r[1] - a) * g < 1.6 or max(abs(axis @ u)) < 0.988:
                continue
            v = u[::-1] * [-1, 1] * hand
            basis = np.array([u, v])
            q = (r - a) @ basis.T * g
            rows = rails((lines - a) @ basis.T * g, score, 0)
            if hand == 1:
                accept(ordered_steps(q, rows, limit, rgb, g, a, basis), a, basis)
            bridge = same_eave(q, rows, limit)
            accept(bridge or canopy_tip(q, rows, limit), a, basis)
    if candidates and all(
        p[0].symmetric_difference(candidates[0][0]).area * g * g < 0.01 for p in candidates[1:]
    ):
        return candidates[0]


def grouped(rows):
    """Pool collinear eave fragments. Count overlapping detections once."""
    remaining = sorted(rows, key=lambda line: line.length * (0.25 + line.score))
    while remaining:
        peak = remaining[-1]
        group = [r for r in remaining if abs(r.at - peak.at) <= 0.32]
        remaining = [r for r in remaining if abs(r.at - peak.at) > 0.32]
        start = min(r.left for r in group)
        end = max(r.right for r in group)
        w = np.array([r.length * (0.25 + r.score) for r in group])
        yield (
            Run(
                start,
                end,
                float(np.average([r.at for r in group], weights=w)),
                max(r.score for r in group),
            ),
            interval(group, start, end),
        )


def turned_wing(q, lines, scores, limit):
    """Recover a side wing on a rotated footprint with a narrower head.

    Work in the observed roof axes. The long side and its bottom return
    anchor the frame. Neither the interior seams nor the disputed short
    edges of the input can determine the width of the wing.
    """
    lo, hi = q.min(0), q.max(0)
    width, height = hi - lo
    if height < 1.4 * width or height < 11:
        return
    # A long edge running obliquely across an otherwise orthogonal roof.
    if not (
        0.10 < abs(q[1, 0] - q[0, 0]) / height < 0.30
        and q[0, 1] - q[1, 1] > 0.80 * height
        and q[0, 0] < 0
        and q[1, 0] < 0
    ):
        return
    vertical = rails(lines, scores, 1)
    horizontal = rails(lines, scores, 0)

    def near(r, i):
        return (
            lo[i] - 2.0 < r.at < hi[i] + 2.0
            and lo[1 - i] - 2.0 < r.left < r.right < hi[1 - i] + 2.0
        )

    upright = list(grouped([r for r in vertical if near(r, 0)]))
    across = list(grouped([r for r in horizontal if near(r, 1)]))
    # Begin at a supported L, then look for its counterpart beyond the
    # weak side. A short run there is expected because of the obstruction.
    backs = [
        r
        for r, length in upright
        if r.at < lo[0] + 0.26 * width and length > 0.55 * height and r.score > 0.65 * limit
    ]
    if len(backs) != 1:
        return
    back = backs[0]
    feet = [
        r
        for r, length in across
        if r.score >= limit
        and length > 0.60 * width
        and abs(r.at - back.right) < 0.8
        and abs(r.left - back.at) < 0.8
        and abs(r.at - hi[1]) < 1.8
        and r.right > hi[0] + 0.4
    ]
    if len(feet) != 1:
        return
    foot = feet[0]
    ends = [
        r
        for r in vertical
        if abs(r.at - foot.right) < 0.8
        and r.at > hi[0] + 0.35
        and r.left < 0
        and r.right < foot.at - 2
        and r.score > 0.15
    ]
    if not ends:
        return
    end = min(ends, key=lambda r: r.left)
    # The head has two distinct anchored side returns. Its transverse
    # seam locates the shoulder on the clear side of the roof.
    tops = [
        r
        for r, length in across
        if abs(r.at - lo[1]) < 1.6
        and length > 0.23 * width
        and r.score > 0.30
        and r.left > back.at + 0.65
        and r.right < end.at - 0.65
    ]
    if len(tops) != 1:
        return
    top = tops[0]
    first = [r for r in vertical if abs(r.left - top.at) < 0.8 and abs(r.at - top.left) < 0.8]
    last = [
        r
        for r in vertical
        if abs(r.left - top.at) < 0.95 and 0 < r.at - top.right < 0.25 * width and r.score > 0.45
    ]
    if not first or not last:
        return
    left = max(first, key=lambda r: r.score)
    right = max(last, key=lambda r: r.score)
    joint = [
        r
        for r, length in across
        if abs(r.at - left.right) < 0.6
        and abs(r.at - back.left) < 1.3
        and abs(r.left - left.at) < 0.75
        and r.score >= limit
    ]
    if len(joint) != 1:
        return
    shoulder = joint[0]
    run = [
        r
        for r in vertical
        if abs(r.at - right.at) < 0.65
        and abs(r.left - right.right) < 0.8
        and abs(r.right - end.left) < 0.85
        and r.score > 0.45
    ]
    if not run:
        return
    corner = max(run, key=lambda r: r.score * r.length)
    reach = (corner.right + end.left) / 2
    mid = (right.at + corner.at) / 2
    result = np.array(
        [
            [back.at, foot.at],
            [back.at, shoulder.at],
            [left.at, shoulder.at],
            [left.at, top.at],
            [mid, top.at],
            [mid, reach],
            [end.at, reach],
            [end.at, foot.at],
        ]
    )
    return result, dict(
        route="rotated",
        runs=8,
        strength=[r.score for r in (back, shoulder, left, top, right, corner, end, foot)],
        inferred=[6],
        driftDegrees=float(np.degrees(np.arctan2(abs(q[1, 0] - q[0, 0]), q[0, 1] - q[1, 1]))),
    )
