"""Find the second valley of a roof wing using a drawn branch and the native aerial."""

import hashlib
import json
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from shapely import covers, linestrings
from shapely.affinity import scale
from shapely.geometry import Polygon

from . import intersecting_pitch_valleys as folds
from . import valley_plane_context as planes
from . import wing_valley_spans as wings
from .intersecting_pitch_evidence import units
from .roof_shape_model import estimates

MODEL = Path(__file__).parent / "data/fold-model/paired-valley-junctions-v1"
EMPTY = np.empty((0, 2, 2))


@cache
def registered():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    data = MODEL.with_suffix(".npz")
    if hashlib.sha256(data.read_bytes()).hexdigest() != card["weights"]:
        raise ValueError("Paired valley weights differ from the model card")
    with np.load(data, allow_pickle=False) as f:
        return card, dict(f)


def rim_distance(points, edges):
    vec = edges[:, 1] - edges[:, 0]
    delta = points[:, None] - edges[:, 0]
    t = ((delta * vec).sum(2) / np.maximum((vec * vec).sum(1), 1e-9)).clip(0, 1)
    return np.linalg.norm(delta - t[:, :, None] * vec, axis=2).min(1)


class JunctionImage:
    def __init__(self, roof, g, views):
        self.shape = scale(roof, xfact=g, yfact=g, origin=(0, 0))
        self.inside = self.shape.buffer(0.0005)
        self.rim = np.concatenate(
            [
                np.stack([ring.coords[:-1], ring.coords[1:]], axis=1)
                for ring in (self.shape.exterior, *self.shape.interiors)
            ]
        )
        self.views = views
        self.edges = [wings.image_edges(v, g) for v in views]
        self.seams = np.concatenate(self.edges)
        self.g = g
        self.relief = np.mean([v.relief_features() for v in views], axis=0)

    def offers(self, seed, tips=()):
        head, outlet = seed
        arm = outlet - head
        length = np.linalg.norm(arm)
        if not 0.85 <= length <= 22:
            return EMPTY
        u = arm / length
        rim = self.rim
        corners = rim[:, 0]
        ends = np.concatenate([corners, np.asarray(tips).reshape(-1, 2)])
        batches = []

        def from_head(target):
            return np.stack([np.broadcast_to(head, target.shape), target], axis=1)

        batches.append(from_head(ends))
        # Allow unequal wings. The next line end can be on an eave, at a photographed
        # junction, or slightly displaced from the first arm's head by a ridge cap.
        optical = self.seams
        if len(optical):
            axis = units(optical[:, 1] - optical[:, 0])
            t = ((head - optical[:, 0]) * axis).sum(1)
            projection = optical[:, 0] + t[:, None] * axis
            near = (np.linalg.norm(projection - head, axis=1) < 0.85) & (
                (t > -1.1) & (t < np.linalg.norm(optical[:, 1] - optical[:, 0], axis=1) + 1.1)
            )
            for side in (0, 1):
                target = optical[near, side]
                batches.extend([from_head(target), np.stack([projection[near], target], axis=1)])
            close_ends = optical.reshape(-1, 2)
            dist = np.linalg.norm(close_ends - head, axis=1)
            close_ends = close_ends[(dist < length * 2.3 + 0.7) & (dist > length * 0.35)]
            batches.append(from_head(close_ends))
        dominant = self.views[0].axis
        axes = np.array([dominant, dominant + np.pi / 2])
        nearby = np.linalg.norm(rim.mean(axis=1) - head, axis=1)
        local = rim[np.argsort(nearby, kind="stable")[:5]]
        vec = local[:, 1] - local[:, 0]
        axes = np.r_[axes, np.arctan2(vec[:, 1], vec[:, 0])]
        if len(optical):
            nearby = np.linalg.norm(optical - head, axis=2).min(1)
            axes = np.r_[axes, np.arctan2(axis[nearby < 0.85, 1], axis[nearby < 0.85, 0])]
        rays = 2 * axes - np.arctan2(u[1], u[0])
        rays = np.unique(np.round(np.column_stack([np.cos(rays), np.sin(rays)]), 4), axis=0)
        batches.append(from_head(head + length * rays))
        # Clip a projected ray to its first intersection with the entire roof boundary.
        if len(rays):
            hits = wings.ray_stops(np.repeat(head[None], len(rays), axis=0), rays, rim, optical)
            batches.append(hits)
        paths = np.concatenate(batches)
        direction = paths[:, 1] - paths[:, 0]
        size = np.linalg.norm(direction, axis=1)
        dot = units(direction) @ u
        ok = (size >= max(0.75, 0.33 * length)) & (size <= min(24, 2.55 * length + 0.4))
        paths = paths[ok & (dot < 0.82) & (dot > -0.86)]
        paths = paths[wings.unique(paths, 0.12)]
        return paths[covers(self.inside, linestrings(paths))]

    def features(self, seed, paths):
        step = paths[:, 1] - paths[:, 0]
        s = seed[1] - seed[0]
        span = np.linalg.norm(step, axis=1)
        base = np.linalg.norm(s)
        u = units(step)
        b = s / base
        mid = units(u + b)
        align = np.arctan2(mid[:, 1], mid[:, 0]) - self.views[0].axis
        start, end = paths[:, 0], paths[:, 1]
        geom = np.column_stack(
            [
                span,
                np.full(len(paths), base),
                np.abs(np.log(span / base)),
                u @ b,
                np.abs(np.sin(2 * align)),
                np.linalg.norm(start - seed[0], axis=1),
                rim_distance(start, self.rim),
                rim_distance(end, self.rim),
                np.linalg.norm(end[:, None] - self.rim[None, :, 0], axis=2).min(1),
                np.full(len(paths), rim_distance(seed[1:], self.rim)[0]),
            ]
        )
        per_view = []
        for view, edges in zip(self.views, self.edges, strict=True):
            local = (paths / self.g - view.origin) * view.scale
            src = (seed[None] / self.g - view.origin) * view.scale
            shade = view.fold_features(local)
            anchor = view.profiles(src)
            # Compare the two roof facets facing into this V along both arms. Absolute
            # contrast alone also responds to steps, shadows and diagonals on one plane.
            inward = np.sign(u[:, 0] * b[1] - u[:, 1] * b[0])[:, None]
            bank = view.sample(view.rgb, local, [-0.65, 0.65], 13)
            other = view.sample(view.rgb, src, [-0.65, 0.65], 13)
            diff = np.median(bank[:, :, 1] - bank[:, :, 0], axis=1) * inward
            mirror = np.median(other[:, :, 0] - other[:, :, 1], axis=1) * inward
            rgb = np.column_stack(
                [
                    abs(diff).mean(1),
                    abs(mirror).mean(1),
                    np.abs(diff - mirror).mean(1),
                    (diff * mirror).mean(1),
                ]
            )
            per_view.append(
                np.column_stack(
                    [
                        shade,
                        np.tile(anchor[0], (len(paths), 1)),
                        rgb,
                        planes.junction_support(paths, edges),
                    ]
                )
            )
        return np.column_stack(
            [
                geom,
                np.mean(per_view, axis=0),
                np.min(per_view, axis=0),
                np.tile(self.relief, (len(paths), 1)),
            ]
        ).astype("f4")

    def outlet_features(self, paths):
        """Read a sector of the aerial around each tip, oriented along the valley line."""
        # Two outlets can have the same raster distance to the eave. Give those ties
        # a stable order even when another caller serialises the same line backwards.
        a, b = paths[:, 0], paths[:, 1]
        reverse = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
        paths = np.where(reverse[:, None, None], paths[:, ::-1], paths)
        v = units(paths[:, 1] - paths[:, 0])
        perp = v[:, ::-1] * [-1, 1]
        per_view = []
        for view in self.views:
            p = (paths / self.g - view.origin) * view.scale
            # A small cap at the foot of a rising step can look like a photographed
            # crease. Look past each end, and across the whole V, at metric distances.
            grey = cv2.GaussianBlur(view.gray.astype("f4"), (0, 0), max(0.6, 0.24 / view.g))

            def sample(field, coordinates):
                h, w = field.shape
                x, y = np.moveaxis(coordinates, -1, 0)
                return field[
                    np.rint(y).astype(int).clip(0, h - 1), np.rint(x).astype(int).clip(0, w - 1)
                ]

            around = []
            for end in (0, 1):
                sign = 1 if end == 0 else -1
                # All sectors are relative to the inward arm; fold clockwise and
                # anticlockwise sectors together so mirrored wings share evidence.
                rings = []
                for radius in (0.45, 0.95, 1.7):
                    phi = np.arange(12) * np.pi / 6
                    unit = (
                        v[:, None] * np.cos(phi)[None, :, None]
                        + perp[:, None] * np.sin(phi)[None, :, None]
                    )
                    sites = p[:, end, None] + sign * radius / view.g * unit
                    heights = sample(view.distance, sites)
                    tones = sample(grey, sites)
                    tones -= tones.mean(1, keepdims=True)
                    for band in (heights, tones):
                        a, b = band[:, 1:6], band[:, 11:6:-1]
                        rings.extend([band[:, [0, 6]], np.minimum(a, b), np.maximum(a, b)])
                around.append(np.column_stack(rings))
            order = sample(view.distance, p[:, 0]) <= sample(view.distance, p[:, 1])
            rims = [np.where(order[:, None], a, b) for a, b in (around, around[::-1])]
            # The footprint-distance envelope of an equal-pitch wing often has a
            # trough along a valley. Use it as an observation alongside the aerial.
            distance = view.sample(view.distance, p, [-1.0, -0.5, 0, 0.5, 1.0], 13)
            trough = np.minimum(distance[:, :, 0], distance[:, :, 4]) - distance[:, :, 2]
            envelope = np.column_stack(
                [
                    np.quantile(trough, [0.2, 0.5, 0.8], axis=1).T,
                    np.quantile(distance[:, :, 2], [0.2, 0.5, 0.8], axis=1).T,
                ]
            )
            features = view.fold_features(p)
            per_view.append(np.column_stack([*rims, envelope, features]))
        return np.column_stack(
            [np.mean(per_view, axis=0), self.relief[None].repeat(len(paths), axis=0)]
        ).astype("f4")


def eligible(graph):
    return bool(
        not graph.get("pairedValleyJunctions")
        and not any(
            graph.get(k)
            for k in (
                "heightSource",
                "roof_line_edits",
                "geometry_reviewed",
                "singlePlaneModel",
                "singlePlaneReview",
                "roofAttachments",
            )
        )
        and graph.get("source") in (None, "aerial")
        and graph.get("roofForm", {}).get("family") != "low-slope"
        and not graph.get("terraceModel", {}).get("heightSource")
        and not any(
            q.get("source") in ("human", "reviewer") or q.get("heightSource")
            for q in graph["lines"]
        )
        and any(q["kind"] == "valley" and len(q["points"]) == 2 for q in graph["lines"])
    )


def pool(ctx, anchors, other, blocked=()):
    paths, matrix, groups = [], [], []
    existing = np.concatenate([anchors, other, np.asarray(blocked).reshape(-1, 2, 2)])
    for i, anchor in enumerate(anchors):
        for side in (0, 1):
            seed = anchor if side == 0 else anchor[::-1]
            proposals = ctx.offers(seed, other.reshape(-1, 2))
            if len(proposals):
                old = np.any([folds.same_branch(p, existing) for p in proposals], axis=1)
                proposals = proposals[~old]
            if len(proposals):
                paths.append(proposals)
                matrix.append(ctx.features(seed, proposals))
                groups.extend([2 * i + side] * len(proposals))
    if not paths:
        return EMPTY, np.empty((0, 0), "f4"), np.empty(0, int)
    return np.concatenate(paths), np.concatenate(matrix), np.asarray(groups)


def confidence(x, weights):
    match, endpoints = estimates(x, weights).T
    return 0.60 * match + 0.40 * endpoints


def select(paths, scores, groups, threshold):
    choices = []
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < threshold:
            break
        if (
            any(groups[i] == groups[j] for j in choices)
            or folds.same_branch(paths[i], paths[choices]).any()
        ):
            continue
        choices.append(i)
    return choices


def apply(graph, roof, g, views, *, capture=None):
    if not eligible(graph) or not views or not 0.025 <= g <= 0.45:
        return graph
    mark = graph.get("eaveKeypoints", {})
    if mark.get("applied"):
        roof = Polygon(mark["ring"], mark.get("holes", []))
        views = [v.with_outline(roof) for v in views]
    if not roof.is_valid or not 15 <= roof.area * g * g <= 2500:
        return graph
    ctx = JunctionImage(roof, g, views)
    card, weights = registered()
    removable = planes.candidates(graph)
    retired = []
    if removable and card.get("outletCheck"):
        check = card["outletCheck"]
        head = {k[7:]: v for k, v in weights.items() if k.startswith("outlet_")}
        paths = np.asarray([q["points"] for q in removable]) * g
        support = outlet_support(ctx.outlet_features(paths), head)
        weak = {
            q["id"]: float(s)
            for q, s in zip(removable, support, strict=True)
            if s < check["cutoff"]
        }
        if weak:
            updated = wings.draw(
                graph, roof, g, [], weak, dict(withdraw=check["cutoff"], add=1.0, pair=2.0)
            )
            kept = {q["id"] for q in updated["lines"]}
            retired = [
                dict(
                    action="withdraw",
                    line=q["id"],
                    points=q["points"],
                    score=round(weak[q["id"]], 5),
                )
                for q in removable
                if q["id"] in weak and q["id"] not in kept
            ]
            if retired:
                graph = {**graph, **{k: updated[k] for k in ("lines", "visibleSeams", "faceAudit")}}
    seeds = [q for q in graph["lines"] if q["kind"] == "valley" and len(q["points"]) == 2]
    anchors = np.asarray([q["points"] for q in seeds]).reshape(-1, 2, 2) * g
    other = (
        np.asarray(
            [q["points"] for q in graph["lines"] if q["kind"] != "valley" and len(q["points"]) == 2]
        ).reshape(-1, 2, 2)
        * g
    )
    blocked = (
        np.asarray(
            [q["points"] for q in graph.get("visibleSeams", []) if len(q.get("points", [])) == 2]
        ).reshape(-1, 2, 2)
        * g
    )
    paths, x, groups = pool(ctx, anchors, other, blocked)
    score = confidence(x, weights) if len(paths) else np.array([])
    if capture is not None:
        capture(paths, score, groups)
    best = select(paths, score, groups, card["reviewCutoff"])
    result = graph
    changes, review = list(retired), []
    for i in best:
        p = paths[i] / g
        item = dict(
            seed=seeds[groups[i] // 2]["id"],
            head=int(groups[i] % 2),
            points=p.round(6).tolist(),
            score=round(float(score[i]), 5),
        )
        if score[i] < card["drawCutoff"]:
            if len(review) < card["maxReviewPerRoof"]:
                review.append({**item, "reason": "below drawing confidence"})
            continue
        updated = folds.insert(result, p, roof, g, score[i], "pitched")
        if updated is None:
            if len(review) < card["maxReviewPerRoof"]:
                review.append({**item, "reason": "conflicts with existing topology"})
            continue
        line = {
            **updated["lines"][-1],
            "source": "paired aerial valley",
            "pairedWith": item["seed"],
        }
        result = {**updated, "lines": [*updated["lines"][:-1], line]}
        changes.append({**item, "action": "draw", "points": line["points"], "line": line["id"]})
    return {
        **result,
        "pairedValleyJunctions": dict(
            weights=card["weights"], changes=changes, review=review, candidates=len(paths)
        ),
    }


def outlet_support(x, head):
    match, partial = estimates(x, head).T
    return np.maximum(match, partial)


def revise(graph, roof, g, views):
    return apply(planes.revise(graph, roof, g, views), roof, g, views)
