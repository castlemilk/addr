"""Propose whole wing ridges, their intersections and returning valleys on the native aerial."""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely.affinity import scale
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient

from . import roof_face_field as fields
from . import roof_face_release as parent
from .direct_valley_inference import sample
from .roof_face_network import unit
from .roof_fold_junctions import intersect

KINDS = ("ridge", "valley", "apex")


@dataclass
class Axis:
    line: np.ndarray
    width: float
    paired: float
    parallel: float
    aligned: float


def span(roof, center, direction):
    """Find the uninterrupted part of an axis containing the paired eave station."""
    bounds = roof.bounds
    radius = np.hypot(bounds[2] - bounds[0], bounds[3] - bounds[1]) + 1
    cross = roof.intersection(
        LineString([center - radius * direction, center + radius * direction])
    )
    for part in getattr(cross, "geoms", (cross,)):
        if part.geom_type == "LineString" and part.distance(Point(center)) < 0.07:
            p = np.asarray(part.coords)[[0, -1]]
            return p if (p[1] - p[0]) @ direction >= 0 else p[::-1]
    return None


class Photo:
    def __init__(self, im, roof, g):
        self.g = g
        self.origin = np.floor(roof.bounds[:2]).astype(int) - 4
        end = np.ceil(roof.bounds[2:]).astype(int) + 5
        gray = np.asarray(im.crop((*self.origin, *end)).convert("L"), dtype=np.float32)
        self.gray = cv2.GaussianBlur(gray, (0, 0), max(0.55, 0.15 / g))
        self.field = fields.infer(im, roof, g)

    def profiles(self, lines):
        """Sample a crease in metres on both flanks at stations along its full length."""
        v = lines[:, 1] - lines[:, 0]
        u = v / np.maximum(1e-8, np.linalg.norm(v, axis=1))[:, None]
        n = np.stack((-u[:, 1], u[:, 0]), axis=1)
        xy = lines[:, :1] + v[:, None] * np.linspace(0.06, 0.94, 21)[None, :, None]
        offsets = np.array([-1.2, -0.68, -0.34, -0.15, 0, 0.15, 0.34, 0.68, 1.2])
        val = sample(
            self.gray,
            (xy[:, :, None] + offsets[None, None, :, None] * n[:, None, None]) / self.g
            - self.origin,
        )
        step = val[:, :, 7] - val[:, :, 1]
        edge = val[:, :, 5] - val[:, :, 3]
        cap = val[:, :, 4] - (val[:, :, 2] + val[:, :, 6]) / 2
        noise = 2 + 0.5 * (
            abs(val[:, :, 1] - val[:, :, 0]) + abs(val[:, :, 8] - val[:, :, 7])
        ).mean(1)
        robust_step = abs(np.median(step, axis=1)) / noise
        sharp = abs(np.mean(edge, axis=1)) / noise
        stripe = abs(cap.mean(1)) / noise
        stable = np.maximum((step > 3).mean(1), (step < -3).mean(1))
        coherence = abs(np.sum(step, axis=1)) / (1 + np.sum(abs(step), axis=1))
        halves = np.minimum(abs(step[:, :10].mean(1)), abs(step[:, 11:].mean(1))) / noise
        return np.column_stack(
            [
                robust_step,
                sharp,
                stripe,
                stable,
                coherence,
                halves,
                np.quantile(abs(edge), 0.25, axis=1) / noise,
                np.std(step, axis=1) / noise,
                np.std(val[:, :, 4], axis=1),
                noise,
            ]
        )

    def align(self, line, roof, width):
        """Allow small lateral/angle corrections only when they strengthen a persistent seam."""
        c = line.mean(0)
        u = unit(line[1] - line[0])
        n = np.array([-u[1], u[0]])
        half = np.linalg.norm(line[1] - line[0]) / 2
        max_move = min(0.85, 0.16 * width)
        d, t = np.meshgrid(np.linspace(-max_move, max_move, 7), np.radians([-5, -2.5, 0, 2.5, 5]))
        d, t = d.ravel(), t.ravel()
        rays = u * np.cos(t[:, None]) + n * np.sin(t[:, None])
        centers = c + n * d[:, None]
        geometry = centers[:, None] + (half * np.array([-1, 1])[:, None]) * rays[:, None]
        x = self.profiles(geometry)
        score = (
            0.32 * x[:, 0]
            + 0.75 * x[:, 1]
            + 1.0 * x[:, 2]
            + 0.3 * x[:, 5]
            - 0.21 * abs(d) / max_move
            - 0.16 * abs(t) / np.radians(5)
        )
        j = int(np.argmax(score))
        if abs(d[j]) < 0.025 and abs(t[j]) < 0.001:
            return None
        out = span(roof, centers[j], rays[j])
        return (
            out if out is not None and np.linalg.norm(out[1] - out[0]) >= 0.62 * half * 2 else None
        )


def axes_for(roof, photo):
    ring = np.asarray(orient(roof.simplify(0.36), sign=1).exterior.coords[:-1])
    if len(ring) < 3 or len(ring) > 100:
        return []
    v = np.roll(ring, -1, axis=0) - ring
    lengths = np.linalg.norm(v, axis=1)
    direction = v / np.maximum(1e-6, lengths[:, None])
    mid = ring + v / 2
    options = []
    for i, j in zip(*np.triu_indices(len(ring), 1), strict=True):
        cosine = -direction[i] @ direction[j]
        if cosine < 0.974 or min(lengths[i], lengths[j]) < 1.55:
            continue
        u = unit(v[i] - v[j])
        n = np.array([-u[1], u[0]])
        width = (mid[j] - mid[i]) @ n
        if not 2.0 <= width <= 24:
            continue
        s0, s1 = sorted([ring[i] @ u, (ring[i] + v[i]) @ u])
        t0, t1 = sorted([ring[j] @ u, (ring[j] + v[j]) @ u])
        lo, hi = max(s0, t0), min(s1, t1)
        paired = hi - lo
        if paired < 1.4 or paired < 0.20 * width:
            continue
        loc = (lo + hi) / 2
        left = mid[i] + direction[i] * ((loc - mid[i] @ u) / (direction[i] @ u))
        right = mid[j] + direction[j] * ((loc - mid[j] @ u) / (direction[j] @ u))
        center = (left + right) / 2
        if not roof.covers(Point(center)) or not roof.buffer(0.026).covers(
            LineString([left, right])
        ):
            continue
        line = span(roof, center, u)
        if line is None or np.linalg.norm(line[1] - line[0]) < 3:
            continue
        options.append(Axis(line, width, paired, cosine, 0.0))
    chosen = []
    for a in sorted(options, key=lambda a: -a.paired):
        if any(
            parent.coincide(a.line, np.array([q.line]), 1) and abs(q.width - a.width) < 0.9
            for q in chosen
        ):
            continue
        chosen.append(a)
        if len(chosen) >= 12:
            break
    result = []
    for a in chosen:
        result.append(a)
        adjusted = photo.align(a.line, roof, a.width)
        if adjusted is not None:
            result.append(Axis(adjusted, a.width, a.paired, a.parallel, 1.0))
    return result


def point_on_axis(point, line, margin):
    lens = np.linalg.norm(line[1] - line[0])
    u = (line[1] - line[0]) / lens
    pos = (point - line[0]) @ u
    return -margin <= pos <= lens + margin


def unique_points(points, gap=0.30):
    selected = []
    for p in points:
        if all(np.linalg.norm(p - q) > gap for q in selected):
            selected.append(p)
    return selected


def wing_geometry(roof, axes):
    """Enumerate valid gable/hip lengths and the outlets joining adjacent roof wings."""
    records = {k: {} for k in KINDS}
    ring = orient(roof.simplify(0.35), sign=1)
    c = np.asarray(ring.exterior.coords[:-1])
    v = np.roll(c, -1, axis=0) - c
    dirs = v / np.maximum(1e-7, np.linalg.norm(v, axis=1))[:, None]
    back = np.roll(dirs, 1, axis=0)
    reentrant = (back[:, 0] * dirs[:, 1] - back[:, 1] * dirs[:, 0]) < -0.38
    inner = roof.buffer(-0.09)
    outer = roof.buffer(0.026)

    def add(k, p, a, mode, nodes, agreement=1.0):
        if k != "apex" and np.linalg.norm(p[1] - p[0]) < 1.25:
            return
        key = (
            tuple(np.rint(p * 12).astype(int).ravel())
            if k == "apex"
            else tuple(sorted(map(tuple, np.rint(p * 12).astype(int))))
        )
        features = [a.width, a.paired, a.parallel, a.aligned, mode, nodes, agreement]
        current = records[k].get(key)
        if current is None or current[1][1] < a.paired:
            records[k][key] = (p, features)

    junctions = []
    for i, a in enumerate(axes):
        p = a.line
        u = unit(p[1] - p[0])
        length = np.linalg.norm(p[1] - p[0])
        joins = []
        for j, b in enumerate(axes):
            if i == j or abs(u @ unit(b.line[1] - b.line[0])) > 0.55:
                continue
            pt = intersect(p, b.line)
            if (
                pt is not None
                and point_on_axis(pt, p, 0.12)
                and point_on_axis(pt, b.line, 0.12)
                and inner.covers(Point(pt))
            ):
                joins.append(pt)
        joins = unique_points(sorted(joins, key=lambda x: (x - p[0]) @ u), gap=0.43)
        centerline = [p[0], *joins, p[1]]
        junctions.extend(joins)
        add("ridge", p, a, 0, len(joins))
        for pt in joins:
            add("apex", pt, a, 1, len(joins))
            for end in p:
                add("ridge", np.array([end, pt]), a, 1, len(joins))
        for start, end in zip(centerline[:-1], centerline[1:], strict=True):
            add("ridge", np.asarray([start, end]), a, 2, len(joins))
        for j in (0, 1):
            add("apex", p[j], a, 0, len(joins))
        if length > a.width * 0.65:
            inset = a.width * 0.50
            left, right = p[0] + u * inset, p[1] - u * inset
            for j, pt in enumerate((left, right)):
                add("apex", pt, a, 3, len(joins))
                add("ridge", np.array([pt, p[1 - j]]), a, 3, len(joins))
                for node in joins:
                    if (node - pt) @ ((1 - 2 * j) * u) > 0.5:
                        add("ridge", np.array([node, pt]), a, 4, len(joins))
            if length > 2 * inset + 1.25:
                add("ridge", np.array([left, right]), a, 4, len(joins))
    nodes = unique_points(junctions, gap=0.35)
    for j in np.flatnonzero(reentrant):
        corner = c[j]
        bisector = unit(back[j] - dirs[j])
        if not inner.covers(Point(corner + bisector * 0.35)):
            continue
        for a in axes:
            for delta in (-16.0, 0.0, 16.0):
                angle = np.radians(delta)
                ray = bisector * np.cos(angle) + np.array([-bisector[1], bisector[0]]) * np.sin(
                    angle
                )
                pt = intersect(np.array([corner, corner + ray]), a.line)
                if pt is None or (pt - corner) @ ray <= 1.25 or not point_on_axis(pt, a.line, 0.10):
                    continue
                dist = np.linalg.norm(pt - corner)
                if dist > min(22, 1.8 * a.width) or not outer.covers(LineString([corner, pt])):
                    continue
                add("valley", np.array([corner, pt]), a, 5, 0, ray @ bisector)
            for pt in nodes:
                diff = pt - corner
                dist = np.linalg.norm(diff)
                if (
                    1.25 <= dist <= min(22, 1.9 * a.width)
                    and unit(diff) @ bisector > 0.73
                    and LineString(a.line).distance(Point(pt)) < 0.19
                    and outer.covers(LineString([corner, pt]))
                ):
                    add("valley", np.array([corner, pt]), a, 6, 1, unit(diff) @ bisector)
    return {k: list(v.values()) for k, v in records.items()}


def measured(im, location, g, graph, *, include_occupied=False):
    if (
        not isinstance(location, Polygon)
        or not location.is_valid
        or not 0.035 <= g <= 0.60
        or location.area * g * g < 12
    ):
        return {k: [] for k in KINDS}
    roof = scale(location, xfact=g, yfact=g, origin=(0, 0))
    photo = Photo(im, location, g)
    axes = axes_for(roof, photo)
    opts = wing_geometry(roof, axes)
    line_rows = graph["lines"]
    orig = np.asarray([r["points"] for r in line_rows]).reshape(-1, 2, 2) * g
    tops = np.asarray([r["point"] for r in graph["apexes"]]).reshape(-1, 2) * g
    prior_tips = orig.reshape(-1, 2)
    field = photo.field
    out = {k: [] for k in KINDS}
    for k, raw in opts.items():
        kept = []
        for p, features in raw:
            if k == "apex":
                occupied = bool(len(tops) and np.linalg.norm(p - tops, axis=1).min() < 0.65)
            else:
                occupied = parent.coincide(p, orig, 1)
            if occupied and not include_occupied:
                continue
            kept.append((p, features, occupied))
        if not kept:
            continue
        pos = np.array([item[0] for item in kept])
        if k != "apex":
            profiles = photo.profiles(pos)
        for i, (p, x, occupied) in enumerate(kept):
            ends = p.reshape(-1, 2)
            near = [roof.boundary.distance(Point(t)) for t in ends]
            to_tip = (
                np.min(np.linalg.norm(ends[:, None] - prior_tips, axis=2), axis=1)
                if len(orig)
                else [12.0]
            )
            to_peak = (
                np.min(np.linalg.norm(ends[:, None] - tops, axis=2), axis=1)
                if len(tops)
                else [12.0]
            )
            geo = [
                np.sqrt(roof.area),
                len(axes),
                len(line_rows),
                min(near),
                max(near),
                min(to_tip),
                max(to_tip),
                min(to_peak),
            ]
            if k == "apex":
                z = np.array([field.at(j, p[None] / g)[0] for j in (2, 3, 4, 5, 6)])
                offsets = 1.1 * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
                level = field.at(2, (p + offsets) / g)
                extra = np.r_[
                    z,
                    z[0] - level.max(),
                    z[0] - level.min(),
                    z[0] - level.mean(),
                    roof.boundary.distance(Point(p)),
                ]
            else:
                extra = np.r_[parent.trial.evidence(p / g, field, g, line_rows), profiles[i]]
            out[k].append(
                dict(
                    points=(p / g).round(5).tolist(),
                    x=np.r_[x, geo, extra].round(5).tolist(),
                    occupied=occupied,
                )
            )
    return out
