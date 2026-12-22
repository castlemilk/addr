"""Compare real roof-surface patches along a proposed crease at native image scale."""

import json
from functools import lru_cache

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from . import aerial_valley_model as base
from . import native_valley_patches as optical

VERSION = "native-valleys-v49-1"
CARD = base.CARD.with_name(VERSION + ".json")
DIGEST = base.DIGEST
WEIGHTS = CARD.with_suffix(".npz")


def signature():
    return dict(
        engine=DIGEST(__file__),
        reader=DIGEST(optical.__file__),
        patch=DIGEST(optical.IMAGE),
        previous=DIGEST(base.CARD),
        ranker=DIGEST(WEIGHTS),
    )


def registered():
    base.registered()
    card = json.loads(CARD.read_bytes())
    if card["version"] != VERSION or signature() != card["sha256"]:
        raise ValueError("Unregistered native valley model")
    return card


def visible_candidates(image, roof, g, graph, reader):
    """Join collinear native edges and support close endpoints on the current face boundaries."""
    opts = {}
    faces = unary_union([Polygon(f["ring"], f["holes"]).boundary for f in graph["roofFaces"]])
    if faces.is_empty:
        return []
    gray = cv2.cvtColor(reader.crop.rgb, cv2.COLOR_RGB2GRAY)
    detected = cv2.createLineSegmentDetector().detect(gray)[0]
    if detected is None:
        return []
    paths = np.asarray(detected).reshape(-1, 2, 2) + reader.crop.origin
    lengths = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1) * g
    inside = roof.buffer(0.008 / g)
    native = []
    for i in np.argsort(-lengths, kind="stable"):
        if lengths[i] < 1.05 or len(native) >= 74:
            break
        p = paths[i]
        if inside.covers(LineString(p)) and roof.boundary.distance(Point(p.mean(0))) * g > 0.30:
            native.append(p)

    def add(path):
        a, b = path
        if not inside.covers(LineString(path)):
            return
        d = b - a
        size = np.linalg.norm(d)
        u = d / max(size, 1e-5)
        if not 1.05 < size * g < 26:
            return
        lo, hi = -2.4 / g, size + 2.4 / g
        ray = LineString((a + u * lo, a + u * hi))
        intercept = faces.intersection(ray)
        knots = []
        for piece in getattr(intercept, "geoms", (intercept,)):
            if piece.geom_type == "Point" and not piece.is_empty:
                knots.append((np.asarray(piece.coords[0]) - a) @ u)
        left = [k for k in knots if -2.4 / g <= k <= 0.44 / g]
        right = [k for k in knots if size - 0.44 / g <= k <= size + 2.4 / g]
        if not left or not right:
            return
        lo = min(left, key=abs)
        hi = min(right, key=lambda v: abs(v - size))
        if (hi - lo) * g < 1:
            return
        snapped = np.array([a + u * lo, a + u * hi])
        if not inside.covers(LineString(snapped)):
            return
        for points, start, end in (
            (snapped, [], []),
            (
                np.array([a if lo < 0 else snapped[0], b if hi > size else snapped[1]]),
                [snapped[0]] if lo < -0.10 / g else [],
                [snapped[1]] if hi > size + 0.10 / g else [],
            ),
        ):
            key = tuple(sorted(tuple(p) for p in np.rint(points * g / 0.13)))
            opts.setdefault(
                key,
                dict(
                    uid=None,
                    points=points.tolist(),
                    sources=["native seam"],
                    head=np.asarray(start).tolist(),
                    tail=np.asarray(end).tolist(),
                ),
            )

    for p in native:
        add(p)
    for i, p in enumerate(native):
        d = p[1] - p[0]
        size = np.linalg.norm(d)
        u = d / size
        n = u[::-1] * [-1, 1]
        for q in native[i + 1 :]:
            v = q[1] - q[0]
            if abs(v @ u) < np.linalg.norm(v) * 0.986:
                continue
            along = (q - p[0]) @ u
            across = (q - p[0]) @ n
            if np.max(abs(across)) * g > 0.49 or max(0, along.min() - size, -along.max()) * g > 1.2:
                continue
            origin = p[0] + n * across.mean() / 2
            add(np.array([origin + u * min(0, along.min()), origin + u * max(size, along.max())]))
    return list(opts.values())


def prepare(image, roof, g, graph):
    old = base.registered()
    rows, context, x = base.observations(image, roof, g, graph)
    form, prob = base.probabilities(context, x, base.heads(old["sha256"]["weights"]))
    weak = base.removals(rows, form, base.rank(form, prob), old["policy"])
    reader = optical.Reader(image, roof, g)
    more = visible_candidates(image, roof, g, graph, reader)
    rows.extend(more)
    if not rows:
        return rows, form, weak, np.empty((0, 3)), np.empty(0)
    data, c = reader.inputs([r["points"] for r in rows])
    native = optical.probabilities(data, c)
    for q, features in zip(rows, c, strict=True):
        pts = np.asarray(q["points"])
        edge = sorted(roof.boundary.distance(Point(z)) * g for z in pts)
        q["comparison"] = np.r_[
            features, edge, np.log1p(roof.area * g * g), len(graph["roofFaces"])
        ].tolist()
    prior = np.r_[base.rank(form, prob), np.full(len(more), 0.10)]
    return rows, form, weak, native, prior


def group(row):
    if row.get("change"):
        return "existing role"
    if "native seam" in row["sources"]:
        return "native"
    if any(k in row["sources"] for k in ("wing", "skeleton", "ridge-end")):
        return "eave"
    return "junction"


@lru_cache(maxsize=2)
def head(sha):
    if DIGEST(WEIGHTS) != sha:
        raise ValueError("Changed native line selection weights")
    with np.load(WEIGHTS, allow_pickle=False) as z:
        return {key: z[key] for key in z}


def evidence(rows, form, native, prior):
    if not rows:
        return np.empty((0, 0))
    paths = np.asarray([q["points"] for q in rows])
    directions = paths[:, 1] - paths[:, 0]
    length = np.linalg.norm(directions, axis=1).clip(1e-5)
    u = directions / length[:, None]
    n = u[:, ::-1] * [-1, 1]
    mid = paths.mean(1)
    delta = mid[:, None] - mid[None]
    parallel = np.abs(u @ u.T) > 0.981
    across = np.abs(np.einsum("ijk,ik->ij", delta, n))
    along = np.abs(np.einsum("ijk,ik->ij", delta, u))
    agree = (
        parallel
        & (across < np.maximum(0.75, 0.055 * length[:, None]))
        & (along < 0.32 * length[:, None])
        & (np.minimum(length[:, None], length) > 0.63 * np.maximum(length[:, None], length))
    )
    np.fill_diagonal(agree, False)
    flags = np.asarray(
        [[k in q["sources"] for k in (*base.geometry.SOURCES, "native seam")] for q in rows],
        dtype=float,
    )
    optical = native[:, 1] / (native[:, 1] + native[:, 2] + 0.32 * native[:, 0] + 1e-6)
    return np.column_stack(
        [
            native,
            optical,
            prior,
            np.asarray([q["comparison"] for q in rows]),
            flags,
            (agree.astype(float) @ flags).clip(0, 2),
            np.where(agree, optical[None], 0).max(1),
            np.where(agree, prior[None], 0).max(1),
            np.broadcast_to(form, (len(rows), len(form))),
            np.array([bool(q.get("change")) for q in rows]),
        ]
    )


def ranks(rows, native, prior, form):
    if not rows:
        return np.zeros(0)
    prediction = base.estimate(evidence(rows, form, native, prior), head(DIGEST(WEIGHTS)))
    return (0.76 * prediction[:, 0] + 0.24 * prediction[:, 1]) * (1 - 0.42 * prediction[:, 2])


def remove(graph, rows, form, weak, native, options):
    out = graph
    ids = set()
    for i, r in enumerate(rows):
        if (
            r.get("uid")
            and (r["uid"] in weak or form[1] >= options["simpleRemove"])
            and native[i, 1] < options["retain"]
        ):
            ids.add(r["uid"])
    if ids:
        hidden = [
            {
                **q,
                "kind": "unclassified",
                "possibleKind": "valley",
                "reviewReason": "native valley patch check",
            }
            for q in graph["lines"]
            if q["id"] in ids
        ]
        out = {
            **graph,
            "lines": [q for q in graph["lines"] if q["id"] not in ids],
            "visibleSeams": [*graph.get("visibleSeams", []), *hidden],
        }
    return out, [dict(action="withhold", lineId=q["id"]) for q in graph["lines"] if q["id"] in ids]


def decode(roof, g, graph, rows, form, weak, native, prior, policy):
    new, changes = remove(graph, rows, form, weak, native, policy)
    if form[1] > policy["simpleMax"] or form[0] < policy["anyMin"]:
        return new, changes
    scores = ranks(rows, native, prior, form)
    for i in np.argsort(-scores, kind="stable"):
        q = rows[i]
        if q["uid"] or scores[i] < policy["cuts"][group(q)]:
            continue
        after = base.geometry.attach(new, q, roof, g, scores[i])
        if after is None or not base.previous.previous.valid(after, roof, g):
            continue
        action = "relabel" if q.get("change") else "add"
        changes.append(
            dict(
                action=action,
                lineId=q.get("change") or after["lines"][-1]["id"],
                sources=q["sources"],
            )
        )
        new = after
        break
    return new, changes


def revise(image, roof, g, graph):
    card = registered()
    items = prepare(image, roof, g, graph)
    out, actions = decode(roof, g, graph, *items, card["policy"])
    return {
        **out,
        "aerialValleyChanges": actions,
        "source": "aerial",
        "version": VERSION,
        "checkpointSha256": DIGEST(CARD),
    }


def predict(image, roof, g):
    return revise(image, roof, g, base.previous.predict(image, roof, g))
