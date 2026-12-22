"""Use the aerial and face geometry to defer an unsupported valley classification."""

import json
from functools import lru_cache

import numpy as np
from shapely.geometry import Polygon

from . import roof_valley_face_cuts as parent

VERSION = "valley-face-quality-v39.1"
CARD = parent.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
DIGEST = parent.DIGEST


def attributes(im, roof, g, field, graph, earlier):
    valleys = [e for e in graph["lines"] if e["kind"] == "valley"]
    if not valleys:
        return np.empty((0, 0))
    parts = {f["id"]: Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]}
    options = []
    details = []
    for e in valleys:
        sizes = sorted(parts[k].area * g * g for k in e["faces"])
        a, b = np.asarray(e["points"])
        line_m = np.linalg.norm(a - b) * g
        support = []
        for pt in (a, b):
            ends = [
                (np.linalg.norm(pt - np.asarray(tip)) * g, other["kind"])
                for other in graph["lines"]
                if other["id"] != e["id"]
                for tip in other["points"]
            ]
            support.append(sum(d < 0.08 and kind != "valley" for d, kind in ends))
        options.append(dict(owner=e["faces"][0], source=[], points=e["points"], seam=e["id"]))
        sides = np.array(sizes) / max(0.25, line_m)
        details.append(
            [
                e.get("score", 0.5),
                *np.log1p(sizes),
                *np.log1p(sides),
                *sorted(support),
                len(valleys),
                float(e["id"].startswith("valley-cut-")),
            ]
        )
    corners = list(parent.returns.corners(roof, g))
    return np.column_stack(
        (parent.attributes(im, roof, g, field, graph, earlier, options, corners), details)
    ).astype(np.float32)


def identity():
    return dict(engine=DIGEST(__file__), parent=DIGEST(parent.CARD), weights=DIGEST(WEIGHTS))


@lru_cache(maxsize=2)
def _load(raw, actual):
    spec = json.loads(raw)
    if spec["version"] != VERSION or spec["sha256"] != dict(actual):
        raise ValueError("Valley evidence weights changed")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        weights = {k: f[k] for k in f.files}
    return spec, weights


def registered():
    parent.registered()
    return _load(CARD.read_bytes(), tuple(identity().items()))


def defer(graph, predictions, threshold):
    valleys = [q for q in graph["lines"] if q["kind"] == "valley"]
    if len(valleys) != len(predictions):
        raise ValueError("Expected a score for every labelled valley")
    drop = {q["id"] for q, p in zip(valleys, predictions, strict=True) if p < threshold}
    review = [
        *graph.get("visibleSeams", []),
        *[{**q, "kind": "unclassified"} for q in valleys if q["id"] in drop],
    ]
    return {
        **graph,
        "lines": [q for q in graph["lines"] if q["id"] not in drop],
        "visibleSeams": review,
        "faceAudit": {**graph.get("faceAudit", {}), "uncertainBoundaries": len(review)},
        "deferredValleys": len(drop),
    }


def probabilities(x, weights, protect):
    if not len(x):
        return np.empty(0)
    result = parent.parent.joined.plane.rank.probabilities(x, weights)
    # Feature 8 is the earlier aerial detector's support for a valley at this location.
    # A short segment on a longer valley can still merit keeping its classification.
    return np.where(x[:, 8] >= protect, 1.0, result)


def complete(im, roof, g, field, graph, earlier):
    spec, weights = registered()
    x = attributes(im, roof, g, field, graph, earlier)
    probs = probabilities(x, weights, spec["protectPriorAt"])
    return {
        **defer(graph, probs, spec["threshold"]),
        "version": VERSION,
        "checkpointSha256": DIGEST(CARD),
        "status": "reviewed valley evidence trial",
    }


def predict(photo, roof, g):
    field = parent.parent.joined.plane.field_model.infer(photo, roof, g)
    previous = parent.parent.joined.aerial.predict(photo, roof, g)
    planes = parent.parent.joined.plane.predict(photo, roof, g, field=field)
    graph = parent.parent.classify(
        parent.parent.joined.choose(photo, roof, g, previous, planes, field), roof, g, field
    )
    result = parent.complete(photo, roof, g, graph, previous, field)
    return complete(photo, roof, g, field, result, previous)
