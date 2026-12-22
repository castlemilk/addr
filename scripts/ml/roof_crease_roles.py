"""Classify existing shared roof edges using the slope on both sides and along the join."""

import json
from functools import lru_cache

import numpy as np
import shapely
from shapely.geometry import Point, Polygon

from . import measured_valley_branches as measured
from . import roof_join_network as joined
from . import roof_segment_model as segment

KINDS = joined.KINDS
VERSION = "roof-crease-roles-v38.2"
CARD = joined.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
DIGEST = joined.DIGEST


def rows(graph):
    return [*graph["lines"], *graph.get("visibleSeams", [])]


def memberships(p, g, neighbours):
    step = p[1] - p[0]
    u = step / max(1e-8, np.linalg.norm(step))
    n = np.array([-u[1], u[0]])
    mid = p[0] + np.linspace(0.10, 0.90, 9)[:, None] * step
    counts = []
    for offset in (0.30, 0.70, 1.25):
        sides = [mid + sign * offset / g * n for sign in (-1, 1)]
        shared = []
        for a, b in ((0, 1), (1, 0)):
            pair = [
                shapely.contains_xy(face, *side.T)
                for face, side in zip(neighbours, (sides[a], sides[b]), strict=True)
            ]
            shared.append(np.mean(pair[0] & pair[1]))
        counts.append(max(shared))
    return counts


def features(roof, g, field, surface, graph):
    items = rows(graph)
    if not items:
        return np.empty((0, 0), np.float32)
    points = np.array([r["points"] for r in items], dtype=float)
    polygons = {f["id"]: Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]}
    tips = points.reshape(-1, 2)
    optical = []
    for p, r in zip(points, items, strict=True):
        a, b = r["faces"]
        neighbours = (polygons[a], polygons[b])
        geom = memberships(p, g, neighbours)
        degree = (np.linalg.norm(p[:, None] - tips[None, :], axis=2) * g < 0.12).sum(1) - 1
        rim = [roof.boundary.distance(Point(pt)) * g for pt in p]
        area = sorted(x.area * g * g for x in neighbours)
        widths = sorted(2 * x.area / max(1e-8, x.length) * g for x in neighbours)
        optical.append(
            [
                *geom,
                np.linalg.norm(p[1] - p[0]) * g,
                *segment.evidence(p, field, g, []),
                *area,
                *widths,
                *sorted(degree),
                *sorted(rim),
                float(r.get("score", 0)),
                *(r["kind"] == k for k in KINDS),
                len(graph["roofFaces"]),
                len(graph["lines"]),
                float(surface is not None),
            ]
        )
    # Apply the same sampling geometry to the photograph's estimated heights
    # and the independently registered metre-height raster.
    estimated = measured.height_features(
        field.maps[2] * 4, field.mask, field.local(points), field.metres, np.ones(len(points))
    )
    observed = np.zeros_like(estimated)
    if surface is not None:
        grid, origin, cell = surface[:3]
        patch = measured.roof_patch(grid, roof, g, np.asarray(origin), cell)
        if patch is not None:
            z, mask, ref = patch
            observed = measured.height_features(
                z, mask, (points - ref) * g / cell, cell, np.ones(len(points))
            )
    return np.nan_to_num(np.column_stack((optical, estimated, observed))).astype(np.float32)


def indices(items):
    return np.array([KINDS.index(r["kind"]) if r["kind"] in KINDS else -1 for r in items], int)


def close_pairs(items, g):
    """Neighbouring descriptions of one join, including a possible opposite crease between them."""
    points = [np.asarray(q["points"], float) for q in items]
    pairs = []
    for i, p in enumerate(points):
        delta = p[1] - p[0]
        normal = np.array([-delta[1], delta[0]]) / max(1e-8, np.linalg.norm(delta))
        for j in range(i):
            q = points[j]
            angle, sp, sq, dist = joined.rails(p, q, g)
            if angle < 0.987 or max(sp, sq) < 0.64 or dist >= 0.85:
                continue
            middle = (p.mean(0) + q.mean(0)) / 2
            between = [
                n
                for n, r in enumerate(points)
                if n not in (i, j)
                and joined.rails(p, r, g)[0] > 0.96
                and joined.rails(p, r, g)[1] > 0.4
                and abs((r.mean(0) - middle) @ normal) * g < 0.4 * dist
            ]
            pairs.append((i, j, between))
    return pairs


def decisions(original, scores, policy, eligible, pairs=()):
    role = original.copy()
    if not len(role):
        return role
    best = scores.argmax(1)
    m = scores[np.arange(len(role)), best]
    runner = np.partition(scores, -2, axis=1)[:, -2]
    observed = original >= 0
    existing = np.maximum(0, original)
    if "byKind" in policy:
        add, margin, withdraw, replace = (
            np.asarray([policy["byKind"][k][key] for k in KINDS])[index]
            for key, index in (
                ("add", best),
                ("margin", best),
                ("withdraw", existing),
                ("replace", existing),
            )
        )
    else:
        add, margin, withdraw, replace = (
            policy[key] for key in ("add", "margin", "withdraw", "replace")
        )
    winning = eligible & (m >= add) & (m - runner >= margin)
    current = scores[np.arange(len(role)), existing]
    role[observed & (current < withdraw)] = -1
    take = winning & ((~observed) | ((best != original) & (current < replace)))
    role[take] = best[take]
    for i, j, between in pairs:
        k = role[i]
        if k < 0 or role[j] != k or (original[i] == k and original[j] == k):
            continue
        # Real parallel creases can bound opposite sides of a separate pitched wing.
        if any(
            original[n] == role[n] and role[n] >= 0 and ((k == 2) != (role[n] == 2))
            for n in between
        ):
            continue
        if original[i] == k:
            weaker = j
        elif original[j] == k:
            weaker = i
        else:
            weaker = i if scores[i, k] < scores[j, k] else j
        role[weaker] = original[weaker]
    return role


def eligible(x):
    return (x[:, 0] >= 4 / 9 - 1e-6) & (x[:, 3] >= 0.85) if len(x) else np.empty(0, bool)


def apply(graph, chosen, scores):
    items = rows(graph)
    if len(items) != len(chosen):
        raise ValueError("Every roof boundary needs one decision")
    lines, review = [], []
    for r, k, prob in zip(items, chosen, scores, strict=True):
        if k < 0:
            review.append({**r, "kind": "unclassified"})
        else:
            lines.append(
                r
                if r["kind"] == KINDS[k]
                else {**r, "kind": KINDS[k], "score": round(float(prob[k]), 4)}
            )
    # Keep a predicted summit only if it still belongs to a published crest.
    crest_ends = {tuple(p) for r in lines if r["kind"] in ("ridge", "hip") for p in r["points"]}
    # The plane model rounds summit coordinates separately from its shared boundary vertices.
    tips = np.asarray(list(crest_ends), float).reshape(-1, 2)
    peaks = [
        a
        for a in graph["apexes"]
        if len(tips) and np.min(np.linalg.norm(tips - a["point"], axis=1)) < 0.0002
    ]
    return {
        **graph,
        "lines": lines,
        "visibleSeams": review,
        "apexes": peaks,
        "faceAudit": {**graph.get("faceAudit", {}), "uncertainBoundaries": len(review)},
    }


def identity():
    return dict(
        code=DIGEST(__file__),
        parent=DIGEST(joined.CARD),
        surveyFeatures=DIGEST(measured.__file__),
        photoFeatures=DIGEST(segment.__file__),
        weights=DIGEST(WEIGHTS),
    )


@lru_cache(maxsize=2)
def _load(content, hashes):
    card = json.loads(content)
    if card["version"] != VERSION or card["sha256"] != dict(hashes):
        raise ValueError("Roof crease classifier registration changed")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        heads = [
            {k.split("_", 1)[1]: f[k] for k in f.files if k.startswith(name + "_")}
            for name in KINDS
        ]
    return card, heads


def registered():
    joined.registered()
    return _load(CARD.read_bytes(), tuple(identity().items()))


def probabilities(x, heads):
    if not len(x):
        return np.empty((0, len(KINDS)))
    return np.stack([joined.plane.rank.probabilities(x, w) for w in heads], axis=1)


def classify(graph, roof, g, field, surface=None):
    card, w = registered()
    measured_mode = surface is not None and graph["source"] == "registered heights and aerial"
    policy = card["policy"]["measured" if measured_mode else "aerial"]
    x = features(roof, g, field, surface if measured_mode else None, graph)
    base = indices(rows(graph))
    scores = probabilities(x, w)
    chosen = decisions(base, scores, policy, eligible(x), close_pairs(rows(graph), g))
    updated = apply(graph, chosen, scores) if np.any(chosen != base) else dict(graph)
    return {
        **updated,
        "version": VERSION,
        "checkpointSha256": DIGEST(CARD),
        "status": "classified roof faces trial",
        "reclassifiedJoins": int((base != chosen).sum()),
    }


def predict(photo, roof, g, surface=None):
    from . import scene_measured_valleys

    field = joined.plane.field_model.infer(photo, roof, g)
    planes = joined.plane.predict(photo, roof, g, surface=surface, field=field)
    parent = (
        joined.aerial.predict(photo, roof, g)
        if surface is None
        else scene_measured_valleys.predict(photo, roof, g, surface)
    )
    graph = joined.choose(photo, roof, g, parent, planes, field)
    return classify(graph, roof, g, field, surface)
