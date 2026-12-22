"""Estimate a missing roof corner from two exposed eaves. Keep inferred edges explicit."""

import cv2
import numpy as np
from shapely.geometry import Point, Polygon

from .intersecting_pitch_evidence import units
from .roof_boundary_guidance import _green, _sample

VERSION = "photographed-canopy-eave-v1"


def rail(rgb, a, b, inward, axis, g, angle_limit=6):
    """Fit a photographed eave across independent source stations, ignoring opaque foliage."""
    t = np.linspace(0.08, 0.92, 27)
    middle = (a + b) / 2
    axis = axis * np.sign((b - a) @ axis)
    span = (b - a) @ axis
    if span * g < 2:
        return None
    alpha = np.deg2rad(np.linspace(-angle_limit, angle_limit, 9))
    directions = axis * np.cos(alpha)[:, None] + axis[::-1] * [-1, 1] * np.sin(alpha)[:, None]
    normals = directions[:, ::-1] * [-1, 1] * np.sign((axis[::-1] * [-1, 1]) @ inward)
    angles, shifts = np.meshgrid(np.arange(len(alpha)), np.arange(-1.65, 1.36, 0.09), indexing="ij")
    ids = angles.ravel()
    displacement = shifts.ravel()
    dirs, norm = directions[ids], normals[ids]
    centres = middle + displacement[:, None] / g * norm
    xy = centres[:, None] + (t[None, :, None] - 0.5) * span * dirs[:, None]
    depth = np.array([-0.55, -0.26, -0.09, 0.11, 0.32, 0.65, 1.12])
    probe = xy[:, :, None] + depth[None, None, :, None] / g * norm[:, None, None]
    col = np.concatenate([_sample(rgb, block) for block in np.array_split(probe, 4)])
    # Eave material carries through the inner band. Crease and solar stripes with equally
    # similar material on both sides have little boundary support.
    gray = col @ np.array([0.299, 0.587, 0.114])
    edge = np.linalg.norm(col[:, :, 2] - col[:, :, 3], axis=2) / np.sqrt(3)
    inside = np.linalg.norm(col[:, :, 4] - col[:, :, 6], axis=2)
    outside = np.linalg.norm(col[:, :, 1] - col[:, :, 6], axis=2)
    vegetation = _green(col[:, :, 4]) | _green(col[:, :, 3])
    visible = ~vegetation
    valid = visible & (edge >= 6) & (outside > inside + 5)
    support = valid.mean(1)
    response = np.clip(edge, 0, 38) + 0.40 * np.clip(outside - inside, 0, 65)
    response += 0.18 * np.clip(gray[:, :, 4] - gray[:, :, 1], -30, 30)
    score = (
        np.where(visible, response, 0).mean(1)
        + support * 11
        - abs(displacement) * 3.5
        - abs(alpha[ids]) * 12
    )
    score[support < 0.28] = -np.inf
    if not np.isfinite(score).any():
        return None
    j = int(np.argmax(score))
    return dict(
        centre=centres[j],
        direction=dirs[j],
        support=float(support[j]),
        score=float(score[j]),
        shift=float(displacement[j]),
        stations=xy[j][valid[j]],
    )


def nearest_visible_rail(rgb, segments, rail_fit, hidden_corner, inward, g):
    """Anchor a long extrapolation on the first exposed fascia of the returning pitch."""
    base = rail_fit["centre"]
    axis = rail_fit["direction"]
    normal = axis[::-1] * [-1, 1] * np.sign((axis[::-1] * [-1, 1]) @ inward)
    ranked = []
    for seg in segments:
        delta = seg[1] - seg[0]
        length = np.linalg.norm(delta) * g
        if length < 1.45 or abs(units(delta) @ axis) < 0.990:
            continue
        along = (
            (seg.mean(0) - hidden_corner)
            @ (base - hidden_corner)
            / max(np.linalg.norm(base - hidden_corner), 0.1)
        )
        if not 0 < along * g < np.linalg.norm(base - hidden_corner) * g + 1.2:
            continue
        if np.max(abs((seg - base) @ normal)) * g > 0.70:
            continue
        t = np.linspace(0.12, 0.88, 19)
        pts = seg[0] + t[:, None] * delta
        col = _sample(
            rgb, pts[:, None] + np.array([-0.38, -0.16, 0.16, 0.38])[None, :, None] * normal / g
        )
        z = col @ np.array([0.299, 0.587, 0.114])
        band = z[:, 3] - z[:, 0]
        credible = (band > 13) & ~_green(col[:, 2]) & ~_green(col[:, 3])
        if credible.mean() < 0.48:
            continue
        chosen = units(delta) * np.sign(delta @ axis)
        cost = along * g - 0.2 * min(length, 3) - 0.25 * credible.mean()
        ranked.append(
            (
                cost,
                dict(
                    rail_fit,
                    centre=seg.mean(0),
                    direction=chosen,
                    stations=pts[credible],
                    support=float(credible.mean()),
                    observed=seg,
                ),
            )
        )
    return min(ranked, key=lambda item: item[0])[1] if ranked else rail_fit


def finish_rail(rail_fit, toward, far, segments, rgb, inside, g):
    """Record a real small fascia return where the next exposed stretch changes offset."""
    if "observed" not in rail_fit:
        return []
    seg = rail_fit["observed"]
    u = rail_fit["direction"] * np.sign(rail_fit["direction"] @ (far - toward))
    n = u[::-1] * [-1, 1] * np.sign((u[::-1] * [-1, 1]) @ inside)
    end = seg[np.argmax(seg @ u)]
    options = []
    for points in segments:
        pts = points[np.argsort(points @ u)]
        dx = (pts - end) @ u
        le = np.linalg.norm(pts[1] - pts[0]) * g
        if le < 1.7 or abs(units(pts[1] - pts[0]) @ u) < 0.995:
            continue
        if not -0.4 < dx[0] * g < 1.0 or dx[1] * g < 1.7 or (pts.mean(0) - far) @ u * g > 0.55:
            continue
        gap = (pts[0] - end) @ n * g
        if not 0.23 < abs(gap) < 0.85:
            continue
        t = np.linspace(0.12, 0.88, 17)
        probe = pts[0] + t[:, None] * (pts[1] - pts[0])
        test = _sample(rgb, probe[:, None] + np.array([-0.32, 0.32])[None, :, None] * n / g)
        change = (test[:, 1] - test[:, 0]).mean(1)
        if (change > 10).mean() < 0.58:
            continue
        stop = end + u * (dx[0] / 2)
        nxt = pts[0] + units(pts[1] - pts[0]) * ((stop - pts[0]) @ units(pts[1] - pts[0]))
        foot = pts[0] + units(pts[1] - pts[0]) * ((far - pts[0]) @ units(pts[1] - pts[0]))
        if np.linalg.norm(foot - far) * g > 1.35:
            continue
        options.append((le, [stop, nxt, foot]))
    return max(options, key=lambda q: q[0])[1] if options else []


def straighten_outward_bend(rgb, pts, reference_axis, g):
    """Withdraw an outward kink only when the photograph supports the same rail on both sides."""
    n = len(pts)
    for k in range(n):
        a, m, b = pts[[(k - 1) % n, k, (k + 1) % n]]
        ax = units(b - a)
        ins = ax[::-1] * [-1, 1] * (1 if Polygon(pts).exterior.is_ccw else -1)
        off = (m - a) @ ins * g
        if not -1.7 < off < -0.35 or min(np.linalg.norm(m - a), np.linalg.norm(b - m)) * g < 2.2:
            continue
        base = max((reference_axis, reference_axis[::-1] * [-1, 1]), key=lambda u: abs(u @ ax))
        if abs(base @ ax) < 0.98 or min(units(m - a) @ ax, units(b - m) @ ax) < 0.965:
            continue
        fit = rail(rgb, a, b, ins, base, g, angle_limit=2.0)
        if not fit or fit["support"] <= 0.50:
            continue
        u = fit["direction"]
        c = fit["centre"]
        d = (fit["stations"] - c) @ u
        if not (d.min() < -0.20 * np.linalg.norm(b - a) and d.max() > 0.20 * np.linalg.norm(b - a)):
            continue
        newa = intersect(c, u, a, a - pts[(k - 2) % n])
        newb = intersect(c, u, b, pts[(k + 2) % n] - b)
        if newa is None or newb is None:
            continue
        measured = (c - m) @ ins * g
        if (
            not 0.45 <= measured <= 1.75
            or max(np.linalg.norm(newa - a), np.linalg.norm(newb - b)) * g > 1.2
        ):
            continue
        new = pts.copy()
        new[(k - 1) % n] = newa
        new[(k + 1) % n] = newb
        new = np.delete(new, k, axis=0)
        if Polygon(new).is_valid:
            return new, dict(
                original=m.round(4).tolist(),
                inwardM=round(float(measured), 3),
                support=round(fit["support"], 3),
            )
    return pts, None


def intersect(a, u, b, v):
    matrix = np.column_stack([u, -v])
    if abs(np.linalg.det(matrix)) < 0.2:
        return None
    return a + u * np.linalg.solve(matrix, b - a)[0]


def crossed_material(inside, rgb, g, ccw):
    """Does the old diagonal run through exposed roof material on both sides?"""
    sections = []
    for a, b in zip(inside[:-1], inside[1:], strict=True):
        t = np.linspace(0.12, 0.88, 15)
        axis = units(b - a)
        normal = axis[::-1] * [-1, 1] * (1 if ccw else -1)
        pts = a + t[:, None] * (b - a)
        colours = _sample(
            rgb, pts[:, None] + np.array([-0.56, -0.26, 0, 0.26, 0.56])[None, :, None] * normal / g
        )
        available = ~(_green(colours)).any(1)
        outside = colours[:, :2].mean(1)
        inner = colours[:, -2:].mean(1)
        diff = np.linalg.norm(outside - inner, axis=1) / np.sqrt(3)
        across = np.linalg.norm(colours[:, 1] - colours[:, 3], axis=1) / np.sqrt(3)
        same = (diff < 22) & (across < 17)
        sections.extend(zip(available, same, strict=True))
    v, s = np.array(sections).T
    return float((v & s).mean()), float(v.mean()), float(s[v].mean()) if any(v) else 0.0


def propose(photo, roof, g):
    if not roof.is_valid or not 0.04 <= g <= 0.30:
        return None
    ring = np.array(roof.exterior.coords[:-1])
    if not 5 <= len(ring) <= 48:
        return None
    rgb = np.asarray(photo.convert("RGB"))
    n = len(ring)
    d = np.roll(ring, -1, 0) - ring
    length = np.linalg.norm(d, axis=1) * g
    u = units(d)
    if length.min() < 0.12:
        return None
    # Both main construction axes are estimated from the original perimeter, weighted by visible span.
    axis = u[length.argmax()]
    axes = np.stack([axis, axis[::-1] * [-1, 1]])
    choice = abs(u @ axes.T).argmax(1)
    local = abs((u * axes[choice]).sum(1))
    inward = u[:, ::-1] * [-1, 1] * (1 if roof.exterior.is_ccw else -1)

    def fit(i):
        return rail(rgb, ring[i], ring[(i + 1) % n], inward[i], axes[choice[i]], g)

    detected = cv2.createLineSegmentDetector().detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))[0]
    segments = detected.reshape(-1, 2, 2) if detected is not None else []
    opts = []
    for i in range(n):
        for intervening in (1, 2, 3):
            # A rectangle with one clipped corner has just five vertices.
            # Its single diagonal may be replaced only when both opposite sides survive.
            if n == 5 and intervening != 1:
                continue
            j = (i + intervening + 1) % n
            if (
                choice[i] == choice[j]
                or min(local[i], local[j]) < 0.96
                or min(length[i], length[j]) < 2.7
            ):
                continue
            removed = [(i + v) % n for v in range(1, intervening + 2)]
            inside = ring[removed]
            corner = intersect(inside[0], axes[choice[i]], inside[-1], axes[choice[j]])
            if corner is None or roof.covers(Point(corner)):
                continue
            depth = roof.distance(Point(corner)) * g
            if not 0.65 < depth < 4.5:
                continue
            old_chain = np.concatenate(
                [np.linspace(a, b, 19) for a, b in zip(inside[:-1], inside[1:], strict=True)]
            )
            region = np.concatenate(
                [(1 - t) * old_chain + t * corner for t in (0.17, 0.4, 0.65, 0.87)]
            )
            hidden = _green(_sample(rgb, region)).mean()
            if hidden < 0.23:
                continue
            ra, rb = fit(i), fit(j)
            if not ra or not rb:
                continue
            ra = nearest_visible_rail(rgb, segments, ra, corner, inward[i], g)
            rb = nearest_visible_rail(rgb, segments, rb, corner, inward[j], g)
            corner = intersect(ra["centre"], ra["direction"], rb["centre"], rb["direction"])
            if corner is None or roof.distance(Point(corner)) * g > 5 or roof.covers(Point(corner)):
                continue
            if n == 5:
                # The exposed ends and the two opposite eaves independently establish a rectangle.
                # Preserve those three corners when the image also supports their projected tip.
                parallel = min(abs(u[i] @ u[(j + 1) % n]), abs(u[j] @ u[i - 1]))
                projected = intersect(inside[0], u[i], inside[-1], u[j])
                if (
                    parallel < 0.985
                    or projected is None
                    or np.linalg.norm(corner - projected) * g > 0.5
                ):
                    continue
                corner = projected
            yy, xx = np.mgrid[-2:3, -2:3]
            probes = corner + np.column_stack([xx.ravel(), yy.ravel()]) * (0.16 / g)
            if _green(_sample(rgb, probes)).mean() < 0.45:
                continue
            # Extrapolate only where the two struts actually continue towards one another.
            if (corner - inside[0]) @ u[i] * g < 0.35 or (inside[-1] - corner) @ u[j] * g < 0.35:
                continue
            if (
                min(
                    np.linalg.norm(ra["stations"] - corner, axis=1).min(),
                    np.linalg.norm(rb["stations"] - corner, axis=1).min(),
                )
                * g
                > 6
            ):
                continue
            # Keep the far ends of the two observed rails connected to their original neighbours.
            start, stop = ring[[i, (j + 1) % n]]
            left, right = [], []
            if n > 5:
                start = intersect(ra["centre"], ra["direction"], ring[i], u[i - 1])
                stop = intersect(rb["centre"], rb["direction"], ring[(j + 1) % n], u[(j + 1) % n])
                if start is None or stop is None:
                    continue
                far = np.linalg.norm(np.array([start, stop]) - ring[[i, (j + 1) % n]], axis=1) * g
                left = finish_rail(ra, corner, ring[i], segments, rgb, inward[i], g)
                right = finish_rail(rb, corner, ring[(j + 1) % n], segments, rgb, inward[j], g)
                if (not left and far[0] > 2.1) or (not right and far[1] > 2.1):
                    continue
            ids = [(j + 2 + v) % n for v in range(n - intervening - 3)]
            pts = np.vstack(
                [*(left[::-1] if left else [start]), corner, *(right or [stop]), ring[ids]]
            )
            poly = Polygon(pts, roof.interiors)
            if (
                not poly.is_valid
                or poly.area <= roof.area
                or poly.symmetric_difference(roof).area > roof.area * 0.19
                or np.any(pts < 0)
                or np.any(pts >= photo.size)
            ):
                continue
            pts, withdrawn = straighten_outward_bend(rgb, pts, axis, g)
            finished = Polygon(pts.round(6), roof.interiors)
            if (
                not finished.is_valid
                or finished.is_empty
                or finished.distance(Point(corner)) * g > 0.001
                or finished.symmetric_difference(roof).area > roof.area * 0.19
            ):
                continue
            spans = [
                [
                    corner.round(4).tolist(),
                    rail_fit["stations"][
                        np.argmin(np.linalg.norm(rail_fit["stations"] - corner, axis=1))
                    ]
                    .round(4)
                    .tolist(),
                ]
                for rail_fit in (ra, rb)
            ]
            share, visible, similar = crossed_material(inside, rgb, g, roof.exterior.is_ccw)
            item = dict(
                crossedMaterialShare=round(share, 4),
                visibleAtCut=round(visible, 4),
                sameMaterialWhereVisible=round(similar, 4),
                inferredSpans=spans,
                outwardBend=withdrawn,
                ring=pts.round(6).tolist(),
                holes=[list(h.coords)[:-1] for h in roof.interiors],
                apex=corner.round(4).tolist(),
                sourceEdges=[i, j],
                occludedShare=round(float(hidden), 3),
                supports=[round(ra["support"], 3), round(rb["support"], 3)],
                inferred=True,
            )
            opts.append((hidden * (ra["score"] + rb["score"]), item))
    return max(opts, key=lambda p: p[0])[1] if opts else None
