"""Validate an unbound aerial valley against its adjoining planes and the visible junctions."""

import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from . import colour_edge_junctions as junctions
from . import valley_colour_spans as previous
from . import wing_valley_spans as wings
from .intersecting_pitch_evidence import units
from .roof_shape_model import estimates

MODEL = Path(__file__).parent / "data/fold-model/valley-plane-context-v1"
# The last block is the 24 broad relief measurements supported across the native captures.
RELIEF_COLUMNS = 24


def junction_support(paths, edges):
    """Measure image segments meeting each end, crossing the middle and following either flank."""
    if not len(edges):
        return np.zeros((len(paths), 15))
    v = units(edges[:, 1] - edges[:, 0])
    length = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
    u = units(paths[:, 1] - paths[:, 0])
    t = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    spots = paths[:, :1] + (paths[:, 1:] - paths[:, :1]) * t[None, :, None]
    dif = spots[:, :, None] - edges[None, None, :, 0]
    along = (dif * v).sum(-1)
    normal = (dif * (v[:, ::-1] * [-1, 1])).sum(-1)
    d = np.hypot(normal, np.maximum(-along, along - length).clip(0))
    near = np.exp(-0.5 * (d / 0.50) ** 2)
    ends = np.hypot(normal, np.minimum(abs(along), abs(along - length)))
    end_support = np.exp(-0.5 * (ends / 0.6) ** 2)
    aligned = abs(u @ v.T)[:, None].clip(0, 1)
    cross = np.sqrt(np.maximum(0, 1 - aligned**2))
    follow = (near * aligned**12).max(2)
    # Assign each terminating ray to a side of the proposed crease. A broad through-edge
    # alone does not supply two convergent facets at a roof junction.
    side = (
        (edges.mean(1)[None, None] - spots[:, :, None]) * (u[:, ::-1] * [-1, 1])[:, None, None]
    ).sum(-1)
    rays = end_support * cross
    left = (rays * (side > 0)).max(2)
    right = (rays * (side < 0)).max(2)
    return np.column_stack(
        [
            follow,
            (near * cross).max(2)[:, [0, 2, 4]],
            np.minimum(left, right)[:, [0, 4]],
            np.maximum(left, right)[:, [0, 4]],
            (near * (1 - end_support) * cross).max(2)[:, [0, 2, 4]],
        ]
    )


class PlaneEvidence:
    def __init__(self, roof, g, views):
        self.ctx = junctions.Evidence(roof, g, views)
        self.views = views
        self.edges = [wings.image_edges(v, g) for v in views]
        self.relief = [v.relief_features() for v in views]

    def features(self, paths):
        p, _, _ = self.ctx.orient(paths)
        by_photo = []
        for v, edges, relief in zip(self.views, self.edges, self.relief, strict=True):
            pixel = p / v.g - v.origin * v.scale
            by_photo.append(
                np.column_stack(
                    [
                        v.fold_features(pixel),
                        junction_support(p, edges),
                        np.broadcast_to(relief, (len(p), len(relief))),
                    ]
                )
            )
        return np.column_stack(
            [self.ctx.describe(p), np.mean(by_photo, axis=0), np.min(by_photo, axis=0)]
        ).astype("f4")


def confidence(features, weights):
    match, supported, partial = estimates(features, weights).T
    # A partial valley can support useful geometry even when its complete segment does not match.
    return np.maximum(match, 0.5 * supported + 0.5 * partial)


def valley_likelihood(features, weights):
    head = {k.removeprefix("roof_"): v for k, v in weights.items() if k.startswith("roof_")}
    return estimates(np.asarray(features)[:, -RELIEF_COLUMNS:], head)[:, 0]


@cache
def registered():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    path = MODEL.with_suffix(".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != card["weights"]:
        raise ValueError("Roof plane context weights have changed")
    with np.load(path, allow_pickle=False) as f:
        return card, dict(f)


def candidates(graph):
    if (
        graph.get("heightSource")
        or graph.get("geometry_reviewed")
        or graph.get("roof_line_edits")
        or graph.get("singlePlaneReview")
        or graph.get("source") not in (None, "aerial")
        or graph.get("terraceModel", {}).get("heightSource")
        or graph.get("faceAudit", {}).get("status") != "needs review"
        or any(
            q.get("source") in ("human", "reviewer") or q.get("heightSource")
            for q in graph["lines"]
        )
    ):
        return []
    attached = {
        a
        for ridge in graph.get("crestContacts", {}).get("ridges", [])
        for a in ridge.get("attachedValleys", [])
    }
    return [
        q
        for q in graph["lines"]
        if q["kind"] == "valley"
        and len(q["points"]) == 2
        and not wings.protected(q)
        and not q.get("faces")
        and not q.get("faceSpans")
        and not q.get("openInFace")
        and q["id"] not in attached
    ]


def rim_pair(path, segments, resolution):
    """Find two distinct, nearly parallel image edges spanning the same short connector."""
    if len(segments) < 2:
        return None
    u = units(path[1] - path[0])
    n = u[::-1] * [-1, 1]
    size = np.linalg.norm(path[1] - path[0])
    along = (segments - path[0]) @ u
    across = (segments - path[0]) @ n
    direction = units(segments[:, 1] - segments[:, 0])
    cosine = abs(direction @ u)
    left = along.min(1).clip(0, size)
    right = along.max(1).clip(0, size)
    candidates = np.flatnonzero(
        (cosine >= np.cos(np.deg2rad(13)))
        & ((right - left) >= 0.48 * size)
        & (abs(across.mean(1)) <= 0.85)
    )
    best = None
    for j, i in enumerate(candidates):
        for k in candidates[j + 1 :]:
            if abs(direction[i] @ direction[k]) < np.cos(np.deg2rad(8)):
                continue
            a = max(left[i], left[k])
            b = min(right[i], right[k])
            if b - a < 0.46 * size:
                continue
            # Check separation along their whole common run, allowing the selected
            # connector to touch either observed rim within a native pixel.
            samples = np.array([a, b])
            offsets = np.array(
                [
                    across[h, 0]
                    + (samples - along[h, 0]) * np.diff(across[h])[0] / np.diff(along[h])[0]
                    for h in (i, k)
                ]
            )
            minimum = offsets.min(0)
            maximum = offsets.max(0)
            widths = maximum - minimum
            if (
                widths.min() < max(0.18, 1.3 * resolution)
                or widths.max() > 0.90
                or minimum.max() > resolution
                or maximum.min() < -resolution
            ):
                continue
            strength = (b - a) * abs(direction[i] @ direction[k])
            if best is None or strength > best[0]:
                best = (
                    strength,
                    dict(widthM=round(float(widths.mean()), 3), overlapM=round(float(b - a), 3)),
                )
    return best[1] if best else None


def ambiguous_returns(graph, g, views):
    suggestions = []
    for row in graph["lines"]:
        if (
            row.get("source") != "photographed roof return"
            or not row.get("inferredFromJunctions")
            or row.get("heightSource")
        ):
            continue
        p = np.array(row["points"]) * g
        if p.shape != (2, 2) or not 0.75 <= np.linalg.norm(p[1] - p[0]) <= 3.5:
            continue
        witnesses = []
        for i, view in enumerate(views):
            segments = (view.segments / view.scale + view.origin) * g
            pair = rim_pair(p, segments, view.g)
            if pair:
                witnesses.append(dict(capture=i + 1, **pair))
        if witnesses:
            suggestions.append(dict(line=row["id"], points=row["points"], witnesses=witnesses))
    return suggestions


def apply(current, roof, g, views):
    if current.get("valleyPlaneContext") or not views:
        return current
    if (
        current.get("roof_line_edits")
        or current.get("geometry_reviewed")
        or current.get("heightSource")
        or any(
            q.get("source") in ("reviewer", "human") or q.get("heightSource")
            for q in current["lines"]
        )
    ):
        return current
    uncertain = ambiguous_returns(current, g, views)
    lines = candidates(current)
    if not lines and not uncertain:
        return current
    card, weights = registered()
    advice = dict(weights=card["weights"], changes=[], ambiguousReturns=uncertain)
    result = {**current, "valleyPlaneContext": advice} if uncertain else current
    if not lines:
        return result
    marks = current.get("eaveKeypoints", {})
    if marks.get("applied"):
        roof = Polygon(marks["ring"], marks.get("holes", []))
        views = [v.with_outline(roof) for v in views]
    paths = np.array([q["points"] for q in lines]) * g
    features = PlaneEvidence(roof, g, views).features(paths)
    support = confidence(features, weights)
    broad_score = float(valley_likelihood(features[:1], weights)[0])
    low = broad_score <= card["roofSplit"]
    limit = card["quietRoofCutoff"] if low else card["cutoff"]
    advice.update(
        cutoff=limit,
        roofScore=broad_score,
        lineEvidence=[
            dict(line=q["id"], support=float(s)) for q, s in zip(lines, support, strict=True)
        ],
    )
    result = {**current, "valleyPlaneContext": advice}
    weak = {q["id"]: float(s) for q, s in zip(lines, support, strict=True) if s < limit}
    if not weak:
        return result
    updated = wings.draw(current, roof, g, [], weak, dict(withdraw=limit, add=1.0, pair=2.0))
    remaining = {q["id"] for q in updated["lines"]}
    removed = [
        dict(line=q["id"], support=weak[q["id"]], points=q["points"])
        for q in lines
        if q["id"] in weak and q["id"] not in remaining
    ]
    if not removed:
        return result
    # Move only the affected labels to the review overlay. Keep earlier model provenance.
    return {
        **current,
        "lines": updated["lines"],
        "visibleSeams": updated["visibleSeams"],
        "faceAudit": updated["faceAudit"],
        "valleyPlaneContext": {**advice, "changes": removed},
    }


def revise(graph, roof, g, views):
    if graph.get("valleyPlaneContext"):
        return graph
    return apply(previous.revise(graph, roof, g, views), roof, g, views)
