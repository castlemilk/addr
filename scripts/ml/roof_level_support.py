"""Check whether an outward proposal belongs to the current roof surface."""

import cv2
import numpy as np

from .roof_missing_wings import unit


def sample(rgb, grid):
    # Reshape by candidate to stay below OpenCV's remapping size limit.
    return (
        cv2.remap(
            rgb,
            grid.reshape(len(grid), -1, 2).astype("f4"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        .reshape(*grid.shape[:-1], 3)
        .astype("f4")
        / 255
    )


def mag(a):
    return np.sqrt((a * a).sum(-1))


def photo_features(rgb, g, options):
    """Compare all new eaves to the attachment seam and sample across that seam.

    For a wing the central edge is opposite a single join. A corner has two
    eaves and either two joins or a single chamfer. Reverse winding is neutral.
    """
    pts = np.array([list(q.points) + [q.points[-1]] * (4 - len(q.points)) for q in options])
    n = len(pts)
    wing = np.asarray([q.kind == "wing" for q in options])
    triangle = np.asarray([len(q.points) == 3 for q in options])
    d = np.roll(pts, -1, axis=1) - pts
    centres = pts.mean(1)
    normal = unit(d[:, :, [1, 0]] * [-1, 1])
    normal *= np.sign((normal * (centres[:, None] - pts)).sum(-1, keepdims=True))
    along = pts[:, :, None] + np.linspace(0.09, 0.91, 13)[None, None, :, None] * d[:, :, None]
    # Distances along the normal, from the existing roof across a proposed
    # join or from background across a proposed eave.
    steps = np.arange(-12, 13) * 0.12
    z = sample(rgb, along[:, :, :, None] + normal[:, :, None, None] * (steps / g)[:, None])
    jump = mag(z[:, :, :, 4:] - z[:, :, :, :-4])
    edge = jump.mean(2)
    pole = mag((z[:, :, :, 4:] - z[:, :, :, :-4]).mean(2))
    peak = edge[:, :, 5:16].argmax(-1) + 5
    ix = np.arange(n)[:, None], np.arange(4)[None, :], peak

    def across(a):
        return np.stack([a.mean(2), np.partition(a, 3, axis=2)[:, :, 3], a.std(2)], axis=-1)

    part = []
    for a, b in [(10, 14), (8, 16), (11, 13), (6, 18)]:
        diff = z[:, :, :, b] - z[:, :, :, a]
        part.extend([across(mag(diff)), mag(diff.mean(2))[..., None]])
    for side in (z[:, :, :, 4:11], z[:, :, :, 14:21]):
        mu = side.mean((2, 3))
        light = side.mean(-1)
        part.extend(
            [
                mu,
                light.std((2, 3))[..., None],
                (mu[:, :, 1] - 0.5 * (mu[:, :, 0] + mu[:, :, 2]))[..., None],
                mag(np.diff(side, axis=3)).mean((2, 3))[..., None],
                mag(np.diff(side, axis=2)).mean((2, 3))[..., None],
            ]
        )
    part.append(
        np.stack(
            [
                edge[:, :, 10],
                edge[ix],
                pole[ix],
                edge.max(2),
                pole.max(2),
                np.abs(peak - 10) / 5,
                edge[:, :, 8:13].mean(2),
                edge[:, :, :6].mean(2),
                edge[:, :, 15:].mean(2),
                (edge - pole).mean(2),
                jump[:, :, :, 8:13].max(-1).mean(2),
            ],
            axis=-1,
        )
    )
    # A narrow strip of dark pixels parallel to the attachment is often a
    # cast shadow or open separation between two otherwise similar roofs.
    lum = z.mean(-1)
    valley = np.minimum(lum[:, :, :, 1:-9], lum[:, :, :, 9:-1]) - lum[:, :, :, 5:-5]
    part.extend([valley.mean(2).max(2)[..., None], across(valley.max(-1))])
    desc = np.concatenate(part, axis=2)
    desc[triangle, 2] = desc[triangle, 3]
    wh = wing[:, None]
    outer = np.where(wh, desc[:, 1], (desc[:, 0] + desc[:, 1]) / 2)
    weaker = np.where(wh, np.minimum(desc[:, 0], desc[:, 2]), np.minimum(desc[:, 0], desc[:, 1]))
    join = np.where(wh, desc[:, 3], (desc[:, 2] + desc[:, 3]) / 2)
    strong = np.where(wh, desc[:, 3], np.maximum(desc[:, 2], desc[:, 3]))
    # Two hypotheses for the ends of a roof hip, compared with a parallel
    # pair of strips, so a single isolated bright object has little influence.
    tips = []
    for j in [1, 2]:
        e = unit(normal[:, j - 1] + normal[:, j])
        v = e[:, [1, 0]] * [-1, 1]
        ray = pts[:, j, None] + e[:, None] * np.linspace(0.25, 3.2, 17)[None, :, None] / g
        strip = sample(
            rgb, ray[:, :, None] + v[:, None, None] * (np.arange(-10, 11) * 0.12 / g)[:, None]
        )
        a = strip[:, :, 5:] - strip[:, :, :-5]
        centre = strip[:, :, 2:-3]
        seam = mag(centre - (strip[:, :, 5:] + strip[:, :, :-5]) / 2)
        stats = []
        for field in [
            mag(a).mean(1),
            mag(a.mean(1)),
            seam.mean(1),
            np.partition(seam, 5, axis=1)[:, 5],
        ]:
            stats.extend([field.max(1), field[:, 5:11].max(1), field.max(1) - field.mean(1)])
        tips.append(np.column_stack(stats))
    tips[1] = np.where(wh, tips[1], tips[0])
    return np.column_stack(
        [
            outer,
            join,
            outer - join,
            weaker,
            strong,
            weaker - strong,
            np.minimum(*tips),
            np.maximum(*tips),
        ]
    ).astype("f4")


def segments(rgb, g):
    """Straight image segments long enough to describe a physical roof edge."""
    lines = cv2.createLineSegmentDetector().detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))[0]
    if lines is None:
        return np.empty((0, 2, 2))
    z = lines.reshape(-1, 2, 2).astype(float)
    return z[mag(z[:, 1] - z[:, 0]) * g > 1.2]


def axes(lines, bounds):
    lo, hi = np.reshape(bounds, (2, 2))
    local = lines[(np.abs(lines.mean(1) - (lo + hi) * 0.5) < (hi - lo) * 0.55).all(1)]
    d = local[:, 1] - local[:, 0]
    w = mag(d) ** 1.4
    votes = np.exp(4j * np.arctan2(d[:, 1], d[:, 0]))
    peak = (votes * w).sum()
    if abs(peak) < 1.0e-5:
        return None
    mask = np.abs(np.angle(votes / peak)) < 0.5
    if mask.sum() < 3:
        return None
    theta = np.angle((votes[mask] * w[mask]).sum()) / 4
    return np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])


def edge_support(lines, corners, g, *, tolerance_m=0.40):
    """Measure the union of observed runs. Duplicate detections count once."""
    fractions = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True):
        along = unit(b - a)
        normal = along[::-1] * [1, -1]
        relative = (lines - a) * g
        near = np.abs(relative @ normal).max(1) <= tolerance_m
        length = mag(b - a) * g
        intervals = np.sort(np.clip(relative[near] @ along, 0, length), axis=1)
        end = total = 0.0
        for lo, hi in sorted(intervals.tolist()):
            total += max(0.0, hi - max(lo, end))
            end = max(end, hi)
        fractions.append(float(min(total / length, 1.0)))
    return fractions


def crossing_panel(lines, axis, p, proposal, g):
    """Find a four-sided cover extending across, and beyond, the proposed addition.

    All corners come from intersections of observed segments. This is evidence
    for review only. A height difference cannot be established from RGB alone.
    """
    from shapely.geometry import Polygon

    if axis is None or proposal.kind != "corner" or len(proposal.points) != 4:
        return None
    section = Polygon(proposal.points)
    if section.area * g * g < 4:
        return None
    q = lines @ axis.T * g
    d = np.abs(q[:, 1] - q[:, 0])
    pos = q.mean(1)
    segments = []
    box = proposal.points @ axis.T * g
    for j in (0, 1):
        norm = 1 - j
        parallel = (d[:, j] > 1.6) & (d[:, norm] < 0.1 * d[:, j])
        near = (pos[:, norm] > box[:, norm].min() - 5) & (pos[:, norm] < box[:, norm].max() + 5)
        spans = (q[:, :, j].min(1) < box[:, j].max() + 2) & (
            q[:, :, j].max(1) > box[:, j].min() - 2
        )
        ids = np.where(parallel & near & spans)[0]
        ids = ids[np.argsort(-d[ids, j])[:18]]
        segments.append([(pos[i, norm], *sorted(q[i, :, j])) for i in ids])

    def fill(side, a, b):
        return max(0, min(side[2], b) - max(side[1], a)) / max(1.0e-6, b - a)

    best = None
    strength = 0
    for top in segments[0]:
        for bottom in segments[0]:
            y0 = top[0]
            y1 = bottom[0]
            if not 2.0 < y1 - y0 < 18 or y1 < box[:, 1].mean() or y0 > box[:, 1].mean():
                continue
            ends = [z for z in segments[1] if fill(z, y0, y1) > 0.32]
            for left in ends:
                for right in ends:
                    x0 = left[0]
                    x1 = right[0]
                    if not 2.0 < x1 - x0 < 18 or x0 > box[:, 0].mean() or x1 < box[:, 0].mean():
                        continue
                    coverage = np.array(
                        [
                            fill(top, x0, x1),
                            fill(bottom, x0, x1),
                            fill(left, y0, y1),
                            fill(right, y0, y1),
                        ]
                    )
                    if (
                        coverage.min() < 0.32
                        or coverage.mean() < 0.65
                        or coverage.mean() <= strength
                    ):
                        continue
                    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) @ axis / g
                    panel = Polygon(corners)
                    if section.intersection(panel).area < 0.4 * section.area:
                        continue
                    if p.intersection(panel).area < 0.12 * panel.area:
                        continue
                    if panel.difference(p.union(section)).area < 0.12 * panel.area:
                        continue
                    strength = float(coverage.mean())
                    best = dict(points=corners.tolist(), coverage=strength)
    if best is not None:
        best["support"] = edge_support(lines, np.asarray(best["points"]), g)
        best["display"] = min(best["support"]) >= 0.65
    return best


def tapered_eave(lines, axis, p, proposal, g):
    """Fit one skewed corner on a long hipped section.

    The two fixed neighbours are projected along the dominant photo axes.
    Require a long transverse edge through the proposed new corner plus a
    supporting parallel segment. Use the transverse edge to place the far end.
    """
    from shapely.geometry import Polygon

    if proposal.kind != "wing" or axis is None or p.interiors:
        return
    z = proposal.points
    width = mag(z[1] - z[2]) * g
    depth = mag(z[1] - z[0]) * g
    if width < 3.5 or width < 4 * depth:
        return
    pts = np.array(p.exterior.coords[:-1])
    u = unit(z[3] - z[0])
    j = int(np.argmax(np.abs(axis @ u)))
    v = axis[j] * np.sign(axis[j] @ u)
    turn = np.degrees(np.arccos(np.clip(v @ u, -1, 1)))
    if not 3 < turn < 17:
        return
    # Select the original eave that actually contains the join.
    for i, (start, end) in enumerate(zip(pts, np.roll(pts, -1, axis=0), strict=True)):
        along = unit(end - start)
        if abs(along @ u) < 0.9999:
            continue
        join = z[[0, 3]] - start
        if np.max(np.abs(join @ (along[[1, 0]] * [1, -1]))) > 1e-4:
            continue
        if (join @ along).min() < -1.0e-4 or (join @ along).max() > mag(end - start) + 1.0e-4:
            continue
        if width < 0.65 * mag(end - start) * g:
            continue
        for corner, anchor, other in (
            (i, end, pts[i - 1]),
            ((i + 1) % len(pts), start, pts[(i + 2) % len(pts)]),
        ):
            fixed = pts[corner]
            if abs(unit(other - fixed) @ along) > 0.22:
                continue
            tip = anchor + v * ((other - anchor) @ v)
            offset = (tip - fixed) @ unit(z[1] - z[0]) * g
            if not 0.65 * depth < offset < 2.65 * depth or mag(tip - fixed) * g > 3.2:
                continue
            norm = axis[1 - j]
            relative = lines - tip
            a = relative @ v * g
            b = relative @ norm * g
            lengths = mag(lines[:, 1] - lines[:, 0]) * g
            across = (np.abs(a).max(1) < 0.85) & (np.min(np.abs(b), axis=1) < 1.3) & (lengths > 1.9)
            side = (np.abs(b).max(1) < 0.85) & (np.min(np.abs(a), axis=1) < 1.3) & (lengths > 1.9)
            if not across.any() or not side.any():
                continue
            # Keep the long run on the roof bearing. The observed orthogonal
            # edge fixes the stop instead of the possibly misplaced far corner.
            transverse = a[across].mean(1)
            stop = np.average(transverse, weights=lengths[across])
            tip = tip + v * (stop / g)
            offset = (tip - fixed) @ unit(z[1] - z[0]) * g
            if offset < 0 or mag(tip - fixed) * g > 3.2:
                continue
            new = pts.copy()
            new[corner] = tip
            revised = Polygon(new)
            if not revised.is_valid:
                continue
            patch = Polygon(z)
            add = revised.difference(p)
            cut = p.difference(revised)
            if (
                add.area < 0.45 * patch.area
                or add.intersection(patch).area < 0.40 * patch.area
                or cut.area > add.area
            ):
                continue
            return dict(
                ring=new.tolist(), corner=int(corner), angle=float(turn), offset=float(offset)
            )


def routes(wing, surface, level, features, floors):
    """The same screening is used on survey trials and on local candidates.

    features columns are previous rank, image score, old score, roof, hip,
    weaker eave, stronger eave, diagonal, common junction and distance.
    """
    _, prob, early, roof, hip, leg, _, diag, joint, _ = features.T
    quality = surface * (1 - level)
    # Allow the original and later selectors to corroborate each other
    # when the level head is unambiguous. Do not require hips on flat roofs.
    agree = (
        (~wing)
        & (prob > 0.5)
        & (early > 0.5)
        & (roof > 0.5)
        & (quality > 0.5)
        & (level < 0.1)
        & (leg > 0.05)
    )
    high = (
        (quality > np.asarray(floors)[wing.astype(int)])
        & (roof > 0.5)
        & (prob > 0.5)
        & (early > 0.5)
        & (leg > 0.10)
    )
    paired = wing & (roof > 0.5) & (leg > 0.10) & (diag > 0.10) & (hip > 0.10)
    supported = paired & (quality > 0.50)
    # Here the proposed rectangle only locates the affected eave. Its
    # geometry will be discarded if a corner fit succeeds.
    taper = paired & (joint > 0.5)
    return quality, agree | high, supported, taper


def decide(roof, g, options, features, surface, level, model, previous, lines, axis, detector=None):
    """Apply at most one repair. Detector support is optional and frame-bound."""
    from shapely.geometry import Polygon

    from .roof_patch_support import aligned_detector, detached_wing

    wing = np.asarray([z.kind == "wing" for z in options], dtype=bool)
    score, independent, backed, taper = routes(wing, surface, level, features, model["floors"])
    valid = aligned_detector(roof, detector)
    panels = []
    for i in np.flatnonzero(~wing):
        panel = crossing_panel(lines, axis, roof, options[i], g)
        if panel:
            panels.append(dict(option=int(i), **panel))

    def block(i):
        p = Polygon(options[i].points)
        return any(Polygon(b["points"]).intersection(p).area > 0.35 * p.area for b in panels)

    def result(idx=None, route="keep", adjustment=None):
        return dict(index=idx, route=route, adjustment=adjustment, panels=panels)

    if previous is not None:
        if block(previous) and level[previous] > 0.5 and features[previous, 3] < 0.5:
            return result(route="separate")
        return result(int(previous), "retained")
    for ix in np.argsort(-score, kind="stable"):
        i = int(ix)
        if not (independent[i] or backed[i] or taper[i]):
            continue
        option = options[i]
        if block(i) or (valid and detached_wing(option, detector, g)):
            continue
        if taper[i] and level[i] < model["levelCeiling"]:
            fit = tapered_eave(lines, axis, roof, option, g)
            if fit is not None:
                return result(i, "taper", fit)
        if independent[i]:
            # A tiny bevel already has two extending edges. Filling a full
            # setback needs the stricter score calibrated on intact roofs.
            small_clip = len(option.points) == 3 and Polygon(option.points).area * g * g < 2
            if small_clip or score[i] > model["floors"][int(wing[i])]:
                return result(i, "consensus")
        if backed[i] and valid:
            patch = Polygon(option.points)
            if patch.intersection(detector).area > 0.5 * patch.area:
                return result(i, "supported")
    return result(route="separate" if panels else "keep")
