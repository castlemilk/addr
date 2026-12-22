"""Whole-roof hypotheses from two registered views of the same native Vicmap image."""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely import Point, Polygon, box, union_all

from .roof_corner_anchors import spans


@dataclass
class Part:
    poly: Polygon
    source: str
    confidence: float
    clipped: bool = False


def iou(a, b):
    inter = a.intersection(b).area
    return float(inter / max(0.001, a.area + b.area - inter))


def instances(masks, scores, offset, g, kind):
    for heat, conf in zip(masks, scores, strict=True):
        if conf < 0.24:
            continue
        h, w = heat.shape
        contours, hierarchy = cv2.findContours(
            (heat > 127).astype("uint8"), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue
        j = max(range(len(contours)), key=lambda j: cv2.contourArea(contours[j]))
        ext = contours[j][:, 0]
        if len(ext) < 3 or cv2.contourArea(ext) * g * g < 4:
            continue
        holes = [
            c[:, 0] + offset
            for t, c in enumerate(contours)
            if hierarchy[0, t, 3] == j and cv2.contourArea(c) * g * g > 1.5
        ]
        raw = Polygon(ext + offset, holes)
        if not raw.is_valid:
            raw = raw.buffer(0)
        if raw.geom_type != "Polygon" or not raw.is_valid or raw.is_empty:
            continue
        boundary = raw.simplify(0.23 / g)
        clip = bool(np.any(ext <= 1) or np.any(ext >= [w - 2, h - 2]))
        if boundary.geom_type == "Polygon" and boundary.is_valid and not boundary.is_empty:
            yield Part(boundary, kind, float(conf), clip)


def primary(votes, point, g):
    click = Point(point)
    faces = [p for p in votes if p.source == "wide" and p.poly.distance(click) * g < 2.5]
    if not faces:
        return None

    def rank(part):
        return part.confidence - min(1, part.poly.distance(click) * g) * 0.6 - 0.23 * part.clipped

    return max(faces, key=rank).poly


def shape_anchors(p, g):
    """Intersect fitted long eaves at a common orientation. Preserve deep returns and oblique runs."""
    a, t, _, length = spans(p)
    if len(t) < 4 or len(t) > 32 or min(length) * g < 0.22:
        return
    angles = np.arctan2(t[:, 1], t[:, 0])
    z = np.sum(length**1.3 * np.exp(4j * angles)) / np.sum(length**1.3)
    if abs(z) < 0.53:
        return
    theta = np.angle(z) / 4
    nearest = np.round((angles - theta) / (np.pi / 2)) * np.pi / 2 + theta
    delta = abs(angles - nearest)
    phi = np.where(delta < np.radians(18), nearest, angles)
    normals = np.stack([-np.sin(phi), np.cos(phi)], 1)
    midpoints = (a + np.roll(a, -1, axis=0)) * 0.5
    lines = np.stack((np.roll(normals, 1, axis=0), normals), axis=1)
    rhs = (midpoints * normals).sum(1)
    if min(np.abs(np.linalg.det(lines))) < 0.25:
        return
    pts = np.linalg.solve(lines, np.stack((np.roll(rhs, 1), rhs), 1)[..., None])[..., 0]
    if max(np.linalg.norm(pts - a, axis=1)) * g > 0.94:
        return
    q = Polygon(pts, p.interiors)
    if q.is_valid and iou(q, p) > 0.94:
        yield q


def add_surface(a, b, g):
    """Allow a gutter gap along a broad return but keep corner contact separate."""
    overlap = a.intersection(b).area
    if overlap / min(a.area, b.area) > 0.27 or a.distance(b) * g > 0.62:
        return None
    seam = min(x.boundary.intersection(y.buffer(0.64 / g)).length * g for x, y in ((a, b), (b, a)))
    if seam < max(2.15, 7 * a.distance(b) * g):
        return None
    # A connecting strip alone cannot establish an attachment.
    u = a.union(b)
    if u.geom_type != "Polygon":
        u = u.buffer(0.34 / g, join_style="mitre").buffer(-0.34 / g, join_style="mitre")
    if u.geom_type != "Polygon" or u.interiors or not u.is_valid:
        return None
    if (u.area - a.area - b.area + overlap) * g * g > seam * 0.6:
        return None
    return u.simplify(0.16 / g)


def hypotheses(p, parts, g, size):
    window = box(0, 0, size[0] - 1, size[1] - 1)
    common = []
    attached = []
    for part in parts:
        if part.clipped:
            continue
        q = part.poly
        overlap = p.intersection(q).area
        if overlap > 0.43 * p.area and 0.47 < q.area / p.area < 2.6:
            common.append(part)
        elif q.area < 1.58 * p.area and p.distance(q) * g < 0.65:
            attached.append(part)
    seeds = [Part(p, "original", 0), *common]
    # Deduplicate the two detections of each cover before connecting a second part.
    distinct = []
    for wing in sorted(attached, key=lambda w: -w.confidence):
        if all(iou(wing.poly, b.poly) < 0.73 for b in distinct):
            distinct.append(wing)
    for source in seeds[:4]:
        combined = source.poly
        n = 0
        for wing in distinct:
            if wing.confidence < 0.35:
                continue
            q = add_surface(source.poly, wing.poly, g)
            if q is not None:
                seeds.append(Part(q, "attach", wing.confidence))
        for wing in distinct:
            if wing.confidence < 0.52:
                continue
            q = add_surface(combined, wing.poly, g)
            if q is not None and q.area / p.area <= 3.5:
                combined = q
                n += 1
                if n > 1:
                    seeds.append(Part(q, "stack", wing.confidence))
    # Reconstruct an entire mask supported jointly by the two fields of view.
    wide = next((z for z in common if z.source == "wide"), None)
    detail = next((z for z in common if z.source == "detail"), None)
    if wide and detail and iou(wide.poly, detail.poly) > 0.56:
        for name, q in [
            ("union", wide.poly.union(detail.poly)),
            ("common", wide.poly.intersection(detail.poly)),
        ]:
            if q.geom_type == "Polygon" and not q.interiors:
                seeds.append(
                    Part(q.simplify(0.19 / g), name, min(wide.confidence, detail.confidence))
                )
    choices = []
    for seed in seeds:
        poly = seed.poly
        variants = [(seed.source, poly)]
        if seed.source != "original" or not p.interiors:
            for tol in (0.43, 0.76):
                simple = poly.simplify(tol / g)
                if not simple.is_valid or simple.geom_type != "Polygon" or simple.area <= 0:
                    continue
                variants.append(("simplify", simple))
                variants.extend(("axes", s) for s in shape_anchors(simple, g))
        if not poly.interiors and poly.area / poly.minimum_rotated_rectangle.area > 0.855:
            variants.append(("rectangle", poly.minimum_rotated_rectangle))
        for name, q in variants:
            if not q.is_valid or q.is_empty or q.geom_type != "Polygon":
                continue
            if name != "original" and (not window.covers(q) or iou(q, p) < 0.27):
                continue
            if name != "original" and p.interiors:
                # A new surface may complete a corner but must leave internal openings intact.
                holes = union_all([Polygon(h) for h in p.interiors])
                if q.intersection(holes).area * g * g > 0.01:
                    continue
            if any(
                abs(a.poly.area - q.area) < max(a.poly.length, q.length) * 0.065 / g
                and q.hausdorff_distance(a.poly) * g < 0.065
                for a in choices
            ):
                continue
            choices.append(Part(q, name, seed.confidence))
    return choices


def edge_features(q, image, g):
    a, t, n, d = spans(q)
    ns = np.array([-0.59, -0.27, -0.10, 0.10, 0.27, 0.59]) / g
    locations = np.linspace(0.04, 0.96, 15)
    probes = (
        a[:, None, None, :]
        + t[:, None, None, :] * d[:, None, None, None] * locations[None, :, None, None]
        + n[:, None, None, :] * ns[None, None, :, None]
    )
    lab = (
        cv2.remap(
            image,
            probes.reshape(-1, len(ns), 2).astype("f"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        .reshape(len(a), -1, len(ns), 3)
        .astype(float)
    )

    def gap(x, y):
        return np.linalg.norm((lab[:, :, x] - lab[:, :, y]) * [0.5, 1.0, 1.0], axis=-1)

    edge = gap(2, 3)
    sides = (gap(0, 1) + gap(4, 5)) * 0.5
    shadow = np.maximum(0, lab[:, :, 1, 0] - lab[:, :, 4, 0])
    align = abs(t * np.roll(t, 1, axis=0)).sum(1)
    f = []
    for v in [
        edge,
        gap(1, 4),
        edge - sides,
        shadow,
        (edge > sides + 4).astype(float),
        lab[:, :, 4, 0] < 44,
    ]:
        z = v.mean(1)
        ends = np.minimum(v[:, :4].mean(1), v[:, -4:].mean(1))
        f.extend(
            [
                np.average(z, weights=d),
                np.quantile(z, 0.2),
                np.average(ends, weights=d),
                np.quantile(ends, 0.2),
            ]
        )
    return f + [
        len(a),
        np.mean(align),
        min(d) * g,
        np.mean(abs(np.sum(t * np.roll(t, 1, axis=0), axis=1)) < 0.1),
    ]


def scores(p, q, views, lab, g):
    """No target, case ID or address enters the scorer."""
    grow = q.difference(p)
    cut = p.difference(q)
    common = [z for z in views if not z.clipped and z.poly.intersects(p)]
    result = []
    for v in ["wide", "detail", "cover"]:
        parts = [a for a in common if a.source == v]
        best = max(parts, key=lambda a: iou(a.poly, q), default=None)
        if best is None:
            result.extend([0.0] * 7)
            continue
        m = best.poly
        i = iou(q, m)
        result.extend(
            (
                i,
                best.confidence,
                q.hausdorff_distance(m) * g,
                m.intersection(q).area / q.area,
                m.intersection(q).area / m.area,
                grow.intersection(m).area / max(0.01, grow.area),
                cut.intersection(m).area / max(0.01, cut.area),
            )
        )
    votes = [z for z in common if z.source != "cover"]
    closest = sorted([iou(q, z.poly) for z in votes], reverse=True)
    side = max(
        (
            a.poly.intersection(grow).area / max(0.01, grow.area)
            for a in views
            if a.poly.intersection(p).area < 0.1 * a.poly.area and a.source != "cover"
        ),
        default=0,
    )
    result.extend(
        [
            max(closest, default=0),
            np.mean((closest + [0, 0])[:2]),
            side,
            q.area / q.minimum_rotated_rectangle.area,
            q.area / q.convex_hull.area,
            q.area * g * g,
            q.length * g,
            q.area / p.area,
            grow.area / p.area,
            cut.area / p.area,
            q.hausdorff_distance(p) * g,
        ]
    )
    # Coverage and independent support for every large proposed addition.
    for source in ["wide", "detail"]:
        contributing = [
            a
            for a in views
            if a.source == source
            and not a.clipped
            and a.confidence >= 0.38
            and a.poly.intersection(q).area > 0.5 * a.poly.area
        ]
        union = union_all([a.poly for a in contributing])
        result.extend(
            [
                min(len(contributing), 5),
                q.intersection(union).area / q.area,
                grow.intersection(union).area / max(0.01, grow.area),
                cut.intersection(union).area / max(0.01, cut.area),
                union.intersection(p).area / p.area,
            ]
        )
    return np.array(result + edge_features(q, lab, g), float)


def features(p, parts, rgb, g):
    opts = hypotheses(p, parts, g, rgb.shape[1::-1])
    if not opts or opts[0].source != "original":
        raise ValueError("Invalid initial geometry")
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    x = np.array([scores(p, o.poly, parts, lab, g) for o in opts])
    return opts, np.column_stack((x, x - x[0])).tolist()
