"""Localise photographed ridge bends and verify individual troughs on the existing roof faces."""

import json
from functools import lru_cache

import numpy as np
import shapely
from shapely.geometry import Point

from . import roof_crest_repair as parent
from . import roof_ridge_bend as bend
from .valley_branches import tree_scores

VERSION = "roof-bends-valleys-v42"
CARD = parent.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
DIGEST = parent.DIGEST


def identity():
    return dict(
        engine=DIGEST(__file__),
        bend=DIGEST(bend.__file__),
        parent=DIGEST(parent.CARD),
        weights=DIGEST(WEIGHTS),
    )


@lru_cache(maxsize=2)
def load(raw, hashes):
    card = json.loads(raw)
    if card["version"] != VERSION or card["sha256"] != dict(hashes):
        raise ValueError("Roof bend model registration mismatch")
    with np.load(WEIGHTS, allow_pickle=False) as w:
        heads = {
            k: {name.split("_", 1)[1]: w[name] for name in w if name.startswith(k + "_")}
            for k in ("bend", "valley", "shape")
        }
    return card["policy"], heads


def registered():
    parent.registered()
    return load(CARD.read_bytes(), tuple(identity().items()))


class ValleyPhoto:
    """Sample only the registered colour image, inferred slopes and footprint."""

    def __init__(self, im, roof, g, field):
        self.photo = np.asarray(im.convert("RGB"))
        self.field = field
        self.roof = shapely.orient_polygons(roof, exterior_cw=False)
        self.g = g
        r = np.array(self.roof.simplify(0.13 / g, preserve_topology=True).exterior.coords[:-1])
        a = r - np.roll(r, 1, axis=0)
        b = np.roll(r, -1, axis=0) - r
        angle = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / np.maximum(
            1e-5, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        )
        self.returns = r[angle < -0.22]
        self.corners = r[np.abs(angle) > 0.22]

    def sample(self, p):
        p = np.asarray(p)
        t, n = bend.axes(p)
        g = self.g
        points = p[0] + np.linspace(0.1, 0.9, 13)[:, None] * (p[1] - p[0])
        bands = np.asarray([-0.95, -0.60, -0.30, -0.15, 0, 0.15, 0.30, 0.60, 0.95])
        xy = points[:, None] + bands[None, :, None] * n / g
        rgb = bend.sample(self.photo, xy)
        gray = rgb.mean(2)
        x = []
        for j in range(4):
            cap = gray[:, 4] - (gray[:, j] + gray[:, 8 - j]) / 2
            edge = rgb[:, j] - rgb[:, 8 - j]
            x.extend(
                [
                    cap.mean(),
                    np.quantile(cap, 0.3),
                    np.quantile(cap, 0.75),
                    abs(cap).mean(),
                    np.linalg.norm(edge.mean(0)),
                    np.linalg.norm(edge, axis=1).mean(),
                ]
            )
        for width in (0.48, 0.95, 1.50):
            left, right = points + n * width / g, points - n * width / g
            L, R = (np.array([self.field.at(k, q) for k in (0, 1)]).T for q in (left, right))
            slope = np.stack([L @ n, -R @ n], axis=1)
            x.extend(
                [
                    slope.min(1).mean(),
                    slope.max(1).mean(),
                    np.mean((L - R) @ n),
                    np.mean(abs((L + R) @ t)),
                    np.mean(np.linalg.norm(L - R, axis=1)),
                ]
            )
        for k in (2, 3, 4, 5, 6):
            h = self.field.at(k, points)
            x.extend([h.mean(), np.quantile(h, 0.22), np.quantile(h, 0.8)])
        for corners in (self.returns, self.corners):
            ds = np.linalg.norm(p[:, None] - corners, axis=2).min(1, initial=20 / g) * g
            x.extend([ds.min(), ds.max()])
        border = [self.roof.boundary.distance(Point(v)) * g for v in p]
        x.extend(
            [
                min(border),
                max(border),
                np.linalg.norm(p[1] - p[0]) * g,
                self.roof.area / max(self.roof.convex_hull.area, 1e-6),
                g,
            ]
        )
        return x


def shape_features(im, roof, g, field, graph, origin=(0, 0)):
    lines = graph["lines"]
    idx = [i for i, q in enumerate(lines) if q["kind"] == "valley"]
    if not idx:
        return np.empty((0, 39))
    allpts = np.array([q["points"] for q in lines]) - np.asarray(origin)
    profiles = parent.parent.parent.parent.photo_profile(im, allpts[idx], g)
    faces = {f["id"]: f for f in graph["roofFaces"]}
    sizes = [
        np.log1p(roof.area * g * g),
        roof.area / max(roof.convex_hull.area, 1e-6),
        len(faces),
        len(lines),
        len(graph["apexes"]),
    ]
    junctions = {}
    for v in allpts.reshape(-1, 2):
        key = tuple(np.round(v, 4))
        junctions[key] = junctions.get(key, 0) + 1
    xs = []
    for i, j in enumerate(idx):
        q = lines[j]
        pts = allpts[j]
        border = [roof.boundary.distance(Point(v)) * g for v in pts]
        degree = [junctions[tuple(np.round(v, 4))] for v in pts]
        sides = [faces.get(k, {}) for k in q.get("faces", [])]
        area = [f.get("areaM2", 0) for f in sides] or [0]
        slope = [f.get("slopeDeg", 0) for f in sides] or [0]
        xs.append(
            [
                *sizes,
                np.linalg.norm(pts[1] - pts[0]) * g,
                min(border),
                max(border),
                min(degree),
                max(degree),
                min(area),
                max(area),
                min(slope),
                max(slope),
                q.get("score", 0.5),
                *parent.segment.evidence(pts, field, g, []),
                *profiles[i],
            ]
        )
    return np.array(xs)


def junction_shape(a, b, g):
    delta = np.linalg.norm(a[:, None] - b, axis=2)
    i, j = np.unravel_index(delta.argmin(), delta.shape)
    u, v = a[1 - i] - a[i], b[1 - j] - b[j]
    lengths = np.array([np.linalg.norm(u), np.linalg.norm(v)])
    cos = np.dot(u, v) / max(lengths.prod(), 1.0e-9)
    return (
        float(delta[i, j] * g),
        float(np.degrees(np.arccos(np.clip(cos, -1, 1)))),
        float(lengths.min() / max(lengths.max(), 1.0e-9)),
    )


def joined_valleys(lines, scores, shape, gates, g, rule):
    evidence = np.column_stack([scores, shape])
    gates = np.asarray(gates)
    accepted = (evidence >= gates).any(axis=1)
    # Take a snapshot. Two unsupported arms must never validate one another.
    anchors = np.flatnonzero(accepted & (scores >= gates[:, 0]))
    for i in np.flatnonzero(~accepted):
        if scores[i] < gates[i, 0] * rule["partialSupport"]:
            continue
        for j in anchors:
            gap, angle, ratio = junction_shape(
                np.asarray(lines[i]["points"]), np.asarray(lines[j]["points"]), g
            )
            if (
                gap <= rule["maxGapM"]
                and rule["minAngle"] <= angle <= rule["maxAngle"]
                and ratio >= rule["minRatio"]
            ):
                accepted[i] = True
                break
    return accepted


def classify_valleys(graph, base, photo, policy, heads, im, roof):
    lines = [q for q in graph["lines"] if q["kind"] == "valley"]
    if not lines:
        return graph, []
    prev = parent.points(base, "valley")
    xs = [photo.sample(q["points"]) for q in lines]
    scores = tree_scores(np.asarray(xs), heads["valley"])
    shape = tree_scores(shape_features(im, roof, photo.g, photo.field, graph), heads["shape"])
    gates = [
        policy[
            "restoredGate"
            if parent.aligned(np.array(q["points"]), prev, photo.g) < 0.68
            else "incumbentGate"
        ]
        for q in lines
    ]
    keep = joined_valleys(lines, scores, shape, gates, photo.g, policy["drainJunction"])
    removed = {}
    for q, s, geo, accepted in zip(lines, scores, shape, keep, strict=True):
        if not accepted:
            removed[q["id"]] = {
                **q,
                "kind": "unclassified",
                "reviewReason": "weak photographic valley evidence",
                "valleyProbability": round(float(s), 4),
                "surfaceSupport": round(float(geo), 4),
            }
    if not removed:
        return graph, []
    return {
        **graph,
        "lines": [q for q in graph["lines"] if q["id"] not in removed],
        "visibleSeams": [*graph.get("visibleSeams", []), *removed.values()],
    }, list(removed)


def refine(im, roof, g, field, graph, base):
    policy, heads = registered()
    layout = graph.get("jointLayout", graph.get("layout", "previous"))
    inherited = layout in ("previous", "earlier", "valley-repair")
    photo = (
        ValleyPhoto(im, roof, g, field)
        if inherited and any(q["kind"] == "valley" for q in graph["lines"])
        else None
    )
    result, removed = (
        classify_valleys(graph, base, photo, policy, heads, im, roof) if photo else (graph, [])
    )
    accepted = []
    for q in graph["lines"]:
        if not bend.crest_junction(graph, q, roof, g):
            continue
        p = np.asarray(q["points"])
        vertices, uv, x = bend.features(
            photo.photo if photo else np.asarray(im.convert("RGB")), p, g
        )
        if not len(vertices):
            continue
        j, confidence = bend.cap_candidates(uv, x, policy["capWeights"])
        if confidence >= policy["capThreshold"]:
            evidence = "photographed ridge cap"
        else:
            scores = tree_scores(x, heads["bend"])
            j = int(scores.argmax())
            if scores[j] < policy["threshold"]:
                continue
            confidence = float(scores[j])
            evidence = "two-arm image profile"
        updated = bend.apply(result, q, vertices[j], g)
        if updated is None:
            continue
        result = updated
        accepted.append(
            dict(
                line=q["id"],
                joint=vertices[j].round(6).tolist(),
                evidence=evidence,
                score=round(confidence, 5),
            )
        )
    seams = result.get("visibleSeams", [])
    return {
        **result,
        "version": VERSION,
        "checkpointSha256": DIGEST(CARD),
        "source": "aerial",
        "status": "ridge bend and valley verification trial",
        "ridgeBends": accepted,
        "valleysDemoted": removed,
        "deferredValleys": len(removed),
        "faceAudit": dict(openFolds=0, uncertainBoundaries=len(seams), status="candidate"),
    }


def complete(im, roof, g, field, previous, base):
    return refine(im, roof, g, field, previous, base)


def predict(im, roof, g):
    joint = parent.parent
    field = joint.plane.field_model.infer(im, roof, g)
    optical = joint.joins.aerial.predict(im, roof, g)
    planes = joint.plane.predict(im, roof, g, field=field)
    roles = joint.parent.parent.parent.classify(
        joint.joins.choose(im, roof, g, optical, planes, field), roof, g, field
    )
    early = joint.parent_drawing(im, roof, g, field, optical, roles)
    base = joint.complete(im, roof, g, field, early, optical)
    return complete(im, roof, g, field, parent.complete(im, roof, g, field, base, early), base)
