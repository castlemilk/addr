"""Generate and measure valley branches in the original aerial and its machine footprint."""

from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np
import shapely
from shapely.affinity import scale
from shapely.geometry import Polygon

from . import fold_retrace, valley_branches, valley_recovery_evidence

KINDS = ("inward_corner", "opposite_arm", "recurring_arm", "existing")
NAMES = (
    "corner",
    "opposite",
    "recurring",
    "previous",
    "length",
    "footprint_solidity",
    "bearing_change",
    "relative_length",
    "corner_distance",
    "convex_distance",
    "near_eave",
    "far_eave",
    "texture",
    "face_contrast",
    "consistent_step",
    "dark_channel",
    "line_support",
    "first_half",
    "second_half",
    "signed_consistency",
    "centre_advantage",
    "above_background",
    "other_arm",
    "valley_junction",
    "native_coverage",
    "native_centre_error",
    *valley_recovery_evidence.CNN_FEATURES,
)


def unit(p):
    u = p[..., 1, :] - p[..., 0, :]
    length = np.linalg.norm(u, axis=-1)
    return u / np.maximum(length[..., None], 1e-8), length


def normal(u):
    return u[..., ::-1] * [-1, 1]


def rotated(u, angles):
    a = np.deg2rad(angles)
    return np.cos(a)[:, None] * u + np.sin(a)[:, None] * normal(u)


@dataclass
class Hypothesis:
    points: np.ndarray
    kind: str
    group: str
    context: tuple


class View:
    def __init__(self, photo, roof, g):
        self.photo, self.roof, self.g = photo, roof, g
        self.origin = np.maximum(0, np.floor(roof.bounds[:2]).astype(int) - 6)
        right = np.minimum(photo.size, np.ceil(roof.bounds[2:]).astype(int) + 7)
        self.grey = np.asarray(photo.crop((*self.origin, *right)).convert("L"), dtype=np.uint8)
        self.simple, corners, self.rays, convex = valley_branches._outline(roof, g)
        self.corners, self.convex = corners * g, convex * g
        self.metric = scale(roof, xfact=g, yfact=g, origin=(0, 0))
        self.edge = self.metric.boundary
        self.safe = self.metric.buffer(0.025)
        self.smooth = cv2.GaussianBlur(self.grey.astype(np.float32), (0, 0), max(0.7, 0.18 / g))

    @cached_property
    def native(self):
        p = fold_retrace.extract(self.photo, self.roof, self.g)[0]
        return p * self.g

    @cached_property
    def raw(self):
        # At this scale a tile line is often stronger than a crease. Smooth at
        # physical wavelengths so longer changes between adjacent faces survive.
        rows = [self.native]
        for blur in (0.18, 0.36):
            band = cv2.GaussianBlur(self.grey, (0, 0), max(0.75, blur / self.g))
            band = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(band)
            detected = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(band)[0]
            if detected is None:
                continue
            p = (detected.reshape(-1, 2, 2) + self.origin) * self.g
            _, length = unit(p)
            p = p[(length >= 0.85) & shapely.covers(self.safe, shapely.linestrings(p))]
            rows.append(p)
        return np.concatenate(rows)

    @cached_property
    def skeleton(self):
        return valley_branches._skeleton(self.simple, self.origin, self.g) * self.g

    def sample(self, locations):
        # cv2.remap limits both output dimensions to 32766; batch along the line axis.
        shape = locations.shape[:-1]
        xy = (locations / self.g - self.origin).astype(np.float32).reshape(-1, 2)
        result = [
            cv2.remap(
                self.smooth,
                pts[:, None, :],
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).ravel()
            for pts in np.array_split(xy, max(1, (len(xy) + 30000 - 1) // 30000))
        ]
        return np.concatenate(result).reshape(shape)

    def appearance(self, p):
        if not len(p):
            return np.empty((0, 10))
        u, _ = unit(p)
        n = normal(u)
        xy = p[:, :1] + (p[:, 1:] - p[:, :1]) * np.linspace(0.12, 0.88, 13)[None, :, None]
        offset = np.array([-0.9, -0.52, -0.25, 0, 0.25, 0.52, 0.9])
        bands = self.sample(xy[:, :, None, :] + n[:, None, None, :] * offset[None, None, :, None])
        a, b, c, d, e, f, h = np.moveaxis(bands, -1, 0)
        step = (e - c) * 0.40 + (f - b) * 0.40 + (h - a) * 0.20
        stripe = (c + e) / 2 - d
        flank = (np.abs(a - b) + np.abs(f - h)) / 2
        excess = np.abs(step) - 0.75 * flank
        signed = np.sign(np.median(step, axis=1))[:, None] * step
        return np.column_stack(
            (
                np.median(flank, axis=1),
                np.median(np.abs(step), axis=1),
                np.quantile(signed, 0.23, axis=1),
                np.median(stripe, axis=1),
                np.mean(excess > 4, axis=1),
                np.mean(excess[:, :6] > 4, axis=1),
                np.mean(excess[:, 7:] > 4, axis=1),
                abs(np.mean(np.sign(step), axis=1)),
                np.median(abs(e - c) - 0.5 * (abs(c - b) + abs(f - e)), axis=1),
                np.median(excess, axis=1),
            )
        )

    def support(self, p):
        """Fraction of stations backed by a collinear native or low-pass segment."""
        if not len(self.raw):
            return np.column_stack((np.zeros(len(p)), np.ones(len(p))))
        v, spans = unit(self.raw)
        result = []
        for batch in np.array_split(p, max(1, (len(p) + 63) // 64)):
            u, _ = unit(batch)
            xy = (
                batch[:, :1]
                + (batch[:, 1:] - batch[:, :1]) * np.linspace(0.07, 0.93, 11)[None, :, None]
            )
            rel = xy[:, :, None, :] - self.raw[None, None, :, 0, :]
            side = np.abs(np.einsum("bsrk,rk->bsr", rel, normal(v)))
            along = np.einsum("bsrk,rk->bsr", rel, v)
            ok = (abs(u @ v.T) > 0.976)[:, None, :] & (along >= -0.24) & (along <= spans + 0.24)
            d = np.min(np.where(ok, side, 2), axis=2, initial=2)
            result.append(
                np.column_stack(((d < 0.36).mean(1), np.median(np.minimum(d, 1), axis=1)))
            )
        return np.concatenate(result)

    def strength(self, p):
        x = self.appearance(p)
        # Station-level evidence emphasises a persistent fold across the two
        # surfaces while limiting the influence of a single hard flashing edge.
        return (
            np.clip(x[:, 2], 0, 35) * 0.28
            + np.clip(x[:, 9], 0, 30) * 0.25
            + 7 * x[:, 4]
            + 2 * x[:, 7]
        )

    def boundary_hits(self, origin, directions, max_span):
        rays = np.stack(
            (np.repeat(origin[None, :], len(directions), axis=0), origin + directions * max_span),
            axis=1,
        )
        hits = shapely.intersection(shapely.linestrings(rays), self.edge)
        found = []
        for i, h in enumerate(hits):
            pts = shapely.get_coordinates(h)
            if len(pts):
                dist = np.linalg.norm(pts - origin, axis=1)
                j = np.argmin(dist)
                if 0.8 < dist[j] <= max_span:
                    found.append((int(i), pts[j]))
        return found


def corner_seeds(view):
    if not len(view.corners) or not len(view.skeleton):
        return
    for i, corner in enumerate(view.corners):
        dist = np.linalg.norm(view.skeleton - corner, axis=2)
        for j, t in np.argwhere(dist < 0.03):
            p = np.array([corner, view.skeleton[j, 1 - t]])
            u, length = unit(p)
            if 1.45 <= length <= 19 and u @ view.rays[i] > 0.92:
                yield i, p
                break


def separated_best(p, values, count):
    """Retain distinct extents and bearings instead of repeated subpixel variants."""
    result = []
    for i in np.argsort(-values, kind="stable"):
        if not result or all(np.max(np.linalg.norm(p[i] - p[j], axis=1)) > 0.53 for j in result):
            result.append(int(i))
        if len(result) >= count:
            break
    return result


def corner_arms(view):
    result = []
    for i, seed in corner_seeds(view):
        start = seed[0]
        u, span = unit(seed)
        ang = np.array([-18, -12, -6, 0, 6, 12, 18])
        dirs = rotated(u, ang)
        size = np.clip(span * np.array([0.72, 0.88, 1.0, 1.18, 1.38]), 1.4, 20)
        tips = (start + dirs[:, None, :] * size[None, :, None]).reshape(-1, 2)
        p = np.stack((np.broadcast_to(start, tips.shape), tips), axis=1)
        p = np.concatenate((seed[None, :, :], p))
        ok = shapely.covers(view.safe, shapely.linestrings(p))
        p = p[ok]
        if not len(p):
            continue
        v, ls = unit(p)
        angle = np.rad2deg(np.arccos(np.clip(v @ u, -1, 1)))
        score = view.strength(p) - 0.085 * angle - 1.6 * abs(np.log(ls / span))
        for j in sorted(set([0, *separated_best(p, score, 5)])):
            candidate = p[j]
            c = (0.0, angle[j], ls[j] / span, 0.0, 0.0)
            result.append(Hypothesis(candidate, "inward_corner", f"corner-{i}", c))
        # A lateral wing can form a second valley, across the same junction,
        # that terminates on a straight eave. Require optical evidence on both arms.
        for j in separated_best(p, score, 3):
            if score[j] < 3.5:
                continue
            node = p[j, 1]
            for side in (-1, 1):
                axes = rotated(side * normal(v[j]), np.array([-16, -8, 0, 8, 16]))
                hits = view.boundary_hits(node, axes, min(18, 1.85 * ls[j] + 0.45))
                if not hits:
                    continue
                qs = np.array([[node, end] for _, end in hits])
                inside = shapely.covers(view.safe, shapely.linestrings(qs))
                qs = qs[inside]
                if not len(qs):
                    continue
                values = view.strength(qs)
                for idx in separated_best(qs, values, 2):
                    _, length = unit(qs[idx])
                    if length < 0.5 * ls[j] or values[idx] < 3.5:
                        continue
                    angle_err = abs(
                        90 - np.rad2deg(np.arccos(np.clip(unit(qs[idx])[0] @ v[j], -1, 1)))
                    )
                    c = (0.0, angle_err, length / ls[j], score[j], 0.0)
                    result.append(Hypothesis(qs[idx], "opposite_arm", f"opposite-{i}-{side}", c))
    return result


def common_junctions(view):
    """Let a crease visible on one side of a projecting wing locate both valley heads."""
    seeds = list(corner_seeds(view))
    if len(seeds) < 2 or not len(view.native):
        return []
    output = []
    for i, a in seeds:
        u, span = unit(a)
        raw = view.native.copy()
        flipped = (raw[:, 1] - raw[:, 0]) @ u < 0
        raw[flipped] = raw[flipped, ::-1]
        axes, lengths = unit(raw)
        reach = (raw - a[0]) @ u
        side = (raw - a[0]) @ normal(u)
        use = (
            (axes @ u > 0.91)
            & (abs(side[:, 0]) < 1.05)
            & (reach[:, 0] > -0.4)
            & (reach[:, 0] < min(2.55, 0.55 * span))
            & (reach[:, 1] > 0.62 * span)
            & (reach[:, 1] < 1.48 * span)
            & (lengths >= 1.2)
        )
        for line, v in zip(raw[use], axes[use], strict=True):
            strength = float(view.strength(line[None])[0])
            if strength < 5.5:
                continue
            for j, b in seeds:
                w, size = unit(b)
                if j == i or abs(w @ v) > 0.50:
                    continue
                # Both inward corners must face this junction and the possible
                # shared point must lie close to each independently proposed head.
                proposals = []
                for advance in (0, 0.45, 0.90):
                    node = line[1] + advance * v
                    p = np.array([b[0], node])
                    direction, length = unit(p)
                    if (
                        direction @ w < 0.93
                        or not 0.64 * size < length < 1.65 * size
                        or np.linalg.norm(node - b[1]) > 2.3
                        or not view.safe.covers(shapely.LineString(p))
                    ):
                        continue
                    q = np.array([a[0], node])
                    if not view.safe.covers(shapely.LineString(q)):
                        continue
                    proposals.append((p, q, length, direction))
                for p, q, length, direction in proposals:
                    angle = np.rad2deg(np.arccos(np.clip(w @ direction, -1, 1)))
                    output.append(
                        Hypothesis(
                            p,
                            "inward_corner",
                            f"corner-{j}",
                            (0.0, angle, length / size, strength, 1.0),
                        )
                    )
                    output.append(
                        Hypothesis(
                            q,
                            "inward_corner",
                            f"corner-{i}",
                            (
                                0.0,
                                np.rad2deg(np.arccos(np.clip(unit(q)[0] @ u, -1, 1))),
                                unit(q)[1] / span,
                                float(view.strength(p[None])[0]),
                                1.0,
                            ),
                        )
                    )
    return output


def recurring_arms(view, layers):
    rows = [
        r
        for r in layers["review"]["lines"]
        if r.get("source") == "pairedRidgeReturns" and r["kind"] == "valley"
    ]
    output = []
    for row in rows:
        p = np.asarray(row["points"]) * view.g
        u, length = unit(p)
        pool = [p]
        # Use the full photographed crease when the earlier review model
        # stopped in its interior. Nearby collinear candidates compete for one arm.
        for native in view.native:
            axis, span = unit(native)
            if abs(axis @ u) < 0.982 or abs((native.mean(0) - p.mean(0)) @ normal(u)) > 0.52:
                continue
            s = np.sort((native - p[0]) @ u)
            if min(length, s[1]) - max(0, s[0]) < 0.49 * min(length, span):
                continue
            pool.append(native)
            for end in (0, 1):
                v = unit(native[[1 - end, end]])[0]
                hits = view.boundary_hits(native[end], v[None, :], 2.3)
                if hits:
                    q = native.copy()
                    q[end] = hits[0][1]
                    if view.safe.covers(shapely.LineString(q)) and view.strength(q[None])[0] >= 3.5:
                        pool.append(q)
        for q in pool:
            if not view.safe.covers(shapely.LineString(q)):
                continue
            v, ls = unit(q)
            output.append(
                Hypothesis(
                    q,
                    "recurring_arm",
                    row["id"],
                    (
                        0.0,
                        np.rad2deg(np.arccos(np.clip(abs(u @ v), 0, 1))),
                        ls / length,
                        0.0,
                        row.get("score", 0),
                    ),
                )
            )
    return output


def features(view, proposals):
    if not proposals:
        return np.empty((0, len(NAMES)))
    p = np.array([r.points for r in proposals])
    _, length = unit(p)

    def nearest(pts):
        if not len(pts):
            return np.full(len(p), 20.0)
        return np.minimum(20, np.linalg.norm(p[:, :, None, :] - pts, axis=3).min(axis=(1, 2)))

    edge = shapely.distance(shapely.points(p.reshape(-1, 2)), view.edge).reshape(-1, 2)
    context = np.asarray([r.context for r in proposals])
    kinds = np.array([r.kind for r in proposals])
    chip, origin, step = valley_recovery_evidence.roof_chip(view.photo, view.roof, view.g)
    network = valley_recovery_evidence.direct
    heat = network.fields(chip, network.deployed()[0])
    return np.column_stack(
        (
            *(kinds == k for k in KINDS),
            length,
            np.full(len(p), view.roof.area / view.roof.convex_hull.area),
            context[:, 1:3],
            nearest(view.corners),
            nearest(view.convex),
            edge.min(1),
            edge.max(1),
            view.appearance(p),
            context[:, 3:],
            view.support(p),
            *valley_recovery_evidence.field_features(p / view.g, heat, origin, step, view.g),
        )
    ).astype(np.float32)


def pool(photo, roof, g, layers):
    if (
        not isinstance(roof, Polygon)
        or not roof.is_valid
        or roof.is_empty
        or not 0.035 <= g <= 0.4
        or not 28 <= roof.area * g * g <= 1800
        or np.any(np.asarray(roof.bounds[:2]) < 1)
        or np.any(np.asarray(roof.bounds[2:]) >= np.asarray(photo.size) - 1)
    ):
        return [], np.empty((0, len(NAMES)), np.float32)
    view = View(photo, roof, g)
    proposals = corner_arms(view) + common_junctions(view) + recurring_arms(view, layers)
    existing = {}
    for layer in layers.values():
        for r in layer["lines"]:
            if r["kind"] == "valley":
                p = np.asarray(r["points"]) * g
                existing[(r["id"], tuple(p.flat))] = Hypothesis(
                    p, "existing", r["id"], (0.0, 0.0, 1.0, 0.0, r.get("score", 0))
                )
    proposals.extend(existing.values())
    return proposals, features(view, proposals)
