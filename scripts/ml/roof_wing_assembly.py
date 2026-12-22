"""Recover intersecting pitched wings from opposing eaves and native photographic seams."""

from dataclasses import dataclass

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from . import fold_retrace
from . import roof_plane_envelope as envelope
from . import roof_valley_face_cuts as cuts


@dataclass
class Wing:
    axis: np.ndarray
    centre: np.ndarray
    half: float
    ends: np.ndarray
    support: float
    mask: np.ndarray


def axes(e, *, narrow=False):
    roof = e.roof
    simple = roof.simplify(0.32, preserve_topology=True)
    coords = np.array(simple.exterior.coords)
    edges = np.diff(coords, axis=0)
    sizes = np.linalg.norm(edges, axis=1)
    use = np.flatnonzero(sizes > 1.25)
    use = use[np.argsort(-sizes[use], kind="stable")[:34]]
    rows = []
    for j, i in enumerate(use):
        for k in use[j + 1 :]:
            a, b = edges[i] / sizes[i], edges[k] / sizes[k]
            if a @ b > -0.975:
                continue
            u = a - b
            u /= np.linalg.norm(u)
            n = np.array([-u[1], u[0]])
            p, q = coords[i : i + 2], coords[k : k + 2]
            lo = max((p @ u).min(), (q @ u).min())
            hi = min((p @ u).max(), (q @ u).max())
            if hi - lo < 1.0:
                continue
            sides = np.array([p.mean(0) @ n, q.mean(0) @ n])
            half = abs(sides[1] - sides[0]) / 2
            if not 1 <= half <= 14:
                continue
            c = n * sides.mean() + u * (hi + lo) / 2
            if not roof.contains(Point(c)):
                continue
            extent = np.linalg.norm(np.subtract(roof.bounds[2:], roof.bounds[:2])) + 1
            pieces = LineString([c - extent * u, c + extent * u]).intersection(roof)
            seg = next(
                (
                    p
                    for p in shapely.get_parts(pieces)
                    if p.geom_type == "LineString" and p.distance(Point(c)) < 0.01
                ),
                None,
            )
            if seg is None or seg.length < max(2.6, 1.12 * half):
                continue
            ends = np.array([seg.coords[0], seg.coords[-1]])
            if (ends[1] - ends[0]) @ u < 0:
                ends = ends[::-1]
            c = ends.mean(0)
            mid = ends[0] + np.linspace(0.03, 0.97, 33)[:, None] * (ends[1] - ends[0])
            side = np.stack(
                [
                    shapely.distance(roof.boundary, shapely.points(mid + s * n * half))
                    < max(0.45, min(0.9, half * 0.15))
                    for s in (-1, 1)
                ]
            )
            support = seg.length * (0.64 * side.all(0).mean() + 0.36 * side.any(0).mean())
            if support < max(1.5, seg.length * 0.19):
                continue
            mask = (np.abs((e.xy - c) @ n) <= half + 0.15) & (
                np.abs((e.xy - c) @ u) <= seg.length / 2 + 0.12
            )
            if mask.sum() >= 4:
                rows.append(Wing(u, c, half, ends, support, mask))
    chosen = []
    covered = np.zeros(len(e.xy), bool)
    while rows and len(chosen) < 5:
        rows = [
            r
            for r in rows
            if (r.mask & ~covered).sum() >= max(3, 0.011 * len(covered))
            and (r.mask & ~covered).sum() / r.mask.sum() >= 0.065
        ]
        if not rows:
            break

        def score(r, covered=covered):
            new = (r.mask & ~covered).sum() / max(1, r.mask.sum())
            return (
                r.support
                * (r.half ** (-1.05 if narrow else 0.5))
                * np.sqrt(new)
                * min(1.0, np.linalg.norm(r.ends[1] - r.ends[0]) / (3 * r.half))
            )

        w = max(rows, key=score)
        novel = (w.mask & ~covered).sum()
        if not novel:
            break
        chosen.append(w)
        covered |= w.mask
        rows = [
            r
            for r in rows
            if not (
                abs(r.axis @ w.axis) > 0.95
                and abs(w.axis[0] * (r.centre - w.centre)[1] - w.axis[1] * (r.centre - w.centre)[0])
                < 0.94 * min(w.half, r.half)
            )
        ]
    return chosen


def photo_axes(im, e, field, wings, *, anchored=False):
    if not wings:
        return []
    from shapely.affinity import affine_transform

    pixels = affine_transform(e.roof, [1 / e.g, 0, 0, 1 / e.g, *e.origin])
    strokes, _ = fold_retrace.extract(im, pixels, e.g)
    optical = (np.asarray(strokes).reshape(-1, 2, 2) - e.origin) * e.g
    result = []
    for w in wings:
        n = np.array([-w.axis[1], w.axis[0]])
        shifts = np.linspace(-1, 1, 7) * min(1.35, 0.28 * w.half)
        proposals = []
        for angle in (-3, 0, 3):
            a = np.deg2rad(angle)
            u = w.axis * np.cos(a) + n * np.sin(a)
            for off in shifts:
                c = w.centre + n * off
                length = np.linalg.norm(w.ends[1] - w.ends[0])
                ends = c + np.array([-0.5, 0.5])[:, None] * length * u
                proposals.append((u, c, ends, angle, off))
        if anchored:
            # A long observed cap can set the exact bearing even when its eaves are
            # skewed. Extend that measured axis only as far as this wing's footprint.
            for p in optical:
                d = p[1] - p[0]
                size = np.linalg.norm(d)
                if size < max(1.6, 0.15 * length):
                    continue
                u = d / size
                if u @ w.axis < 0:
                    u = -u
                ang = np.degrees(np.arccos(np.clip(u @ w.axis, -1, 1)))
                normal = np.array([-u[1], u[0]])
                off = (p.mean(0) - w.centre) @ normal
                if (
                    ang > 8
                    or abs(off) > min(1.6, 0.45 * w.half)
                    or abs((p.mean(0) - w.centre) @ u) > 0.61 * length
                ):
                    continue
                c = w.centre + off * normal
                ends = c + np.array([-0.5, 0.5])[:, None] * length * u
                proposals.append((u, c, ends, ang, off))
        spans = np.stack([r[2] for r in proposals])
        pp = spans / e.g + e.origin
        photo = cuts.photo_profile(im, pp, e.g)
        stations = pp[:, :1] + np.linspace(0.11, 0.89, 13)[None, :, None] * (pp[:, 1:] - pp[:, :1])
        heat = field.at(3, stations.reshape(-1, 2)).reshape(len(spans), -1).mean(1)
        evidence = []
        for (u, c, _ends, a, off), value, h in zip(proposals, photo, heat, strict=True):
            n2 = np.array([-u[1], u[0]])
            if len(optical):
                d = optical[:, 1] - optical[:, 0]
                lens = np.linalg.norm(d, axis=1)
                pr = (optical - c) @ u
                overlap = np.maximum(
                    0, np.minimum(pr.max(1), length / 2) - np.maximum(pr.min(1), -length / 2)
                )
                sep = np.abs((optical.mean(1) - c) @ n2)
                aligned = (np.abs(d @ u) / np.maximum(1e-8, lens)) ** 50
                strength = np.minimum(
                    1, (overlap * aligned * np.exp(-((sep / 0.33) ** 2))).sum() / max(length, 1)
                )
            else:
                strength = 0
            evidence.append(
                (4.5 if anchored else 2.1) * strength
                + 3.4 * value[1]
                + 2.2 * value[5]
                + 0.7 * h
                - 0.14 * abs(off)
                - 0.015 * abs(a)
            )
        u, c, ends, _, _ = proposals[int(np.argmax(evidence))]
        result.append(Wing(u, c, w.half, ends, w.support, w.mask))
    return result


def cap_profiles(im, e, field, wings):
    choices = []
    for i, w in enumerate(wings):
        n = np.array([-w.axis[1], w.axis[0]])
        span = np.linalg.norm(w.ends[1] - w.ends[0])
        both = []
        for end, inward in ((0, w.axis), (1, -w.axis)):
            tip = w.ends[end]
            # Detect wings that join the side of a through-going roof. Both side
            # eaves disappear past the true junction. Cap the extrapolation there.
            flank = tip + np.linspace(0.2, 0.82, 5)[:, None] * w.half * inward
            near = np.array(
                [
                    shapely.distance(e.roof.boundary, shapely.points(flank + s * w.half * n)) < 0.75
                    for s in (-1, 1)
                ]
            )
            crosses = []
            for j, other in enumerate(wings):
                if j == i or abs(inward @ other.axis) > 0.75:
                    continue
                cross = np.linalg.solve(np.stack((inward, -other.axis), axis=1), other.centre - tip)
                if (
                    0.25 * w.half < cross[0] < min(0.6 * span, 1.65 * other.half)
                    and abs(cross[1]) < np.linalg.norm(other.ends[1] - other.ends[0]) * 0.52
                ):
                    crosses.append(float(cross[0]))
            if crosses and not near.all(0).any() and near.mean() < 0.39:
                both.append((min(crosses), True))
                continue
            depths = np.array([0, 0.18, 0.38, 0.68, 1.0]) * min(w.half, 0.38 * span)
            corners = tip + np.array([-1, 1])[:, None] * n * w.half
            arcs = (
                np.array([[corner, tip + d * inward] for d in depths for corner in corners]) / e.g
                + e.origin
            )
            native = cuts.photo_profile(im, arcs, e.g)
            middle = arcs[:, :1] + np.linspace(0.14, 0.86, 7)[None, :, None] * (
                arcs[:, 1:] - arcs[:, :1]
            )
            heat = field.at(4, middle.reshape(-1, 2)).reshape(len(arcs), -1).mean(1)
            evidence = (native[:, 1] + native[:, 5] + 0.25 * heat).reshape(-1, 2)
            # Both diagonal sides should corroborate a hip cap. Include a gabled
            # end without requiring a line to run across its wall.
            strength = 0.6 * evidence.min(1) + 0.4 * evidence.mean(1)
            strength[0] = 0.14 + 0.22 * strength[0]
            depth = float(depths[np.argmax(strength)])
            both.append((depth, False))
        choices.append(both)
    return choices


def photographed_ends(im, e, wings):
    """Fit the two ends independently to the visible ridge cap and the end-wall edge."""
    if not wings:
        return [], []
    lo = np.floor(np.array(e.roof.bounds[:2]) / e.g + e.origin - 3 / e.g).astype(int)
    hi = np.ceil(np.array(e.roof.bounds[2:]) / e.g + e.origin + 3 / e.g).astype(int)
    rgb = np.asarray(im.crop((*lo, *hi)).convert("RGB"), dtype=np.float32) / 255

    def sample(xy):
        at = (xy / e.g + e.origin - lo).astype(np.float32)
        return cv2.remap(
            rgb, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    fitted, caps = [], []
    for wing in wings:
        u = wing.axis
        n = np.array([-u[1], u[0]])
        endpts, evidence = [], []
        for end, inward in ((0, u), (1, -u)):
            tip = wing.ends[end]
            ds, off = np.meshgrid(np.arange(0, 1.26, 0.21), np.arange(-0.6, 0.61, 0.2))
            candidates = tip + ds.ravel()[:, None] * inward + off.ravel()[:, None] * n
            # Follow the capping tile inward. A gable termination should also
            # show the same change across the fascia on either side of the cap.
            length = min(3.5, 0.43 * np.linalg.norm(wing.ends[1] - wing.ends[0]))
            ray = candidates[:, None] + np.linspace(0.10, length, 17)[None, :, None] * inward
            core = sample(ray)
            left, right = sample(ray - 0.25 * n), sample(ray + 0.25 * n)
            centered = np.mean(np.abs(core - 0.5 * (left + right)), axis=(1, 2))
            across = np.linalg.norm(np.mean(left - right, axis=1), axis=1)
            eave = candidates[:, None] + np.linspace(-0.6, 0.6, 9)[None, :, None] * n
            contrast = np.linalg.norm(
                sample(eave + 0.22 * inward) - sample(eave - 0.22 * inward), axis=2
            )
            end_score = np.quantile(contrast, 0.35, axis=1)
            value = (
                2.5 * centered
                + 0.60 * across
                + 0.90 * end_score
                - 0.075 * ds.ravel()
                - 0.065 * abs(off.ravel())
            )
            j = int(value.argmax())
            endpts.append(candidates[j])
            evidence.append(float(ds.ravel()[j]))
        p = np.array(endpts)
        axis = p[1] - p[0]
        axis /= np.linalg.norm(axis)
        # Locate the cap plane on the measured end point. Retain shared faces
        # across an inset roof edge even when the supplied outline includes the fascia.
        bounds = p + np.array([-evidence[0], evidence[1]])[:, None] * axis
        fitted.append(Wing(axis, bounds.mean(0), wing.half, bounds, wing.support, wing.mask))
        caps.append([(d, False) for d in evidence])
    return fitted, caps


def build(e, wings, common_height, end_style, caps=None):
    if not wings:
        return None
    planes = []
    groups = []
    typical = float(np.median([w.half for w in wings]))
    for wi, w in enumerate(wings):
        u = w.axis
        n = np.array([-u[1], u[0]])
        # Equal ridge heights let perpendicular wings meet at a junction even
        # when their spans differ. Equal pitch permits a lower intersecting wing.
        h = (typical if common_height else w.half) * 0.48
        slope = h / w.half
        ps = [
            np.r_[slope * n, h - slope * (n @ w.centre)],
            np.r_[-slope * n, h + slope * (n @ w.centre)],
        ]
        for end, sign in ((0, 1), (1, -1)):
            # Outside the parcel a gabled wing is allowed to reach its end wall.
            # Limit its support immediately beyond that wall on a concave plan.
            cap = (
                "hip"
                if end_style == "hipped" or end_style == "mixed" and w is not wings[0]
                else "gable"
            )
            point = w.ends[end] - (w.half * 1.45 if cap == "gable" else 0) * sign * u
            if caps is not None:
                depth, inside = caps[wi][end]
                if depth > 0.02:
                    steep = slope * 1.7 if inside else h / depth
                    anchor = w.ends[end] + depth * sign * u
                    ps.append(np.r_[sign * steep * u, h - sign * steep * (u @ anchor)])
                    continue
            ps.append(np.r_[sign * slope * u, -sign * slope * (u @ point)])
        groups.append(tuple(range(len(planes), len(planes) + len(ps))))
        planes.extend(ps)
    beta = np.asarray(planes)
    graph = envelope.drawing(e.roof, beta, groups, e.origin, e.g)
    if graph is None:
        return None
    for f in graph["roofFaces"]:
        xy = (
            np.asarray(Polygon(f["ring"], f["holes"]).representative_point().coords[0]) - e.origin
        ) * e.g
        b = beta[envelope.controlling((xy @ beta[:, :2].T + beta[:, 2])[None], groups)[0]]
        f.update(
            planeGradient=b[:2].round(6).tolist(),
            heightReferencePixel=(xy / e.g + e.origin).round(6).tolist(),
            relativeHeightM=round(float(b[:2] @ xy + b[2]), 5),
        )
    return graph


def hypotheses(im, e, field):
    seen = set()
    for narrow in (False, True):
        wings = axes(e, narrow=narrow)
        key = tuple(tuple(w.ends.round(3).ravel()) for w in wings)
        if not wings or key in seen:
            continue
        seen.add(key)
        optical = photo_axes(im, e, field, wings)
        anchored = photo_axes(im, e, field, wings, anchored=True)
        caps = cap_profiles(im, e, field, anchored)
        end_axes, end_caps = photographed_ends(im, e, optical)
        for i, row in enumerate(cap_profiles(im, e, field, end_axes)):
            for j, (depth, inside) in enumerate(row):
                if inside:
                    end_caps[i][j] = (depth, True)
        for common in (True, False):
            graph = build(e, end_axes, common, "gable", end_caps)
            if graph:
                yield (
                    f"{'return' if narrow else 'broad'}-aerial-fascia-{'height' if common else 'pitch'}",
                    graph,
                )
        # Short returns can expose the cap at both ends. A long through-ridge
        # has a longer photographic bearing, and a single eave shadow is a
        # poor reason to rotate it. Also test both constructions on one roof.
        compact = [np.linalg.norm(w.ends[1] - w.ends[0]) < 4 * w.half for w in optical]
        if any(compact) and not all(compact):
            mixed_axes = [
                a if use else b for a, b, use in zip(end_axes, optical, compact, strict=True)
            ]
            mixed_caps = [
                c if use else [(0.0, False), (0.0, False)]
                for c, use in zip(end_caps, compact, strict=True)
            ]
            for i, row in enumerate(cap_profiles(im, e, field, mixed_axes)):
                for j, (depth, inside) in enumerate(row):
                    if inside:
                        mixed_caps[i][j] = (depth, True)
            graph = build(e, mixed_axes, True, "gable", mixed_caps)
            if graph:
                yield f"{'return' if narrow else 'broad'}-combined-fascia-height", graph
        for common in (True, False):
            graph = build(e, anchored, common, "gable", caps)
            if graph:
                yield (
                    f"{'return' if narrow else 'broad'}-seams-caps-{'height' if common else 'pitch'}",
                    graph,
                )
        for name, bank in (("eaves", wings), ("aerial", optical)):
            for common, style in (
                (False, "gable"),
                (True, "gable"),
                (True, "hipped"),
                (False, "mixed"),
            ):
                if len(wings) == 1 and (common and style == "gable" or style == "mixed"):
                    continue
                graph = build(e, bank, common, style)
                if graph:
                    yield (
                        f"{'return' if narrow else 'broad'}-{name}-{style}-{'height' if common else 'pitch'}",
                        graph,
                    )
