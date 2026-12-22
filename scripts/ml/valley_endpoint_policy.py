"""Calibrate repairing an existing open valley separately from introducing a new valley."""

import json
from functools import lru_cache

import numpy as np

from . import valley_endpoint_release as base

field = base.field
VERSION = "valley-endpoint-drawing-v34.1"
CARD = field.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")


def describe(raw, graph, g):
    if not raw:
        return [], np.empty((0, 0))
    pts = np.array([q["points"] for q in raw]) * g
    directions = pts[:, 1] - pts[:, 0]
    length = np.linalg.norm(directions, axis=1)
    directions /= np.maximum(1e-7, length[:, None])
    near = np.minimum(
        np.linalg.norm(pts[:, None] - pts[None], axis=-1).max(-1),
        np.linalg.norm(pts[:, None] - pts[None, :, ::-1], axis=-1).max(-1),
    )
    scores = np.array([q["score"] for q in raw])
    families = np.array([q["anchor"] >= 1000 for q in raw])
    eligible = [q for q in graph["lines"] if q["kind"] == "valley"]
    kinds = []
    features = []
    for i, q in enumerate(raw):
        same = []
        for old in eligible:
            p = np.asarray(old["points"]) * g
            dist = np.linalg.norm(p - pts[i, 0], axis=1)
            j = int(dist.argmin())
            if dist[j] <= 0.78 and field.wings.unit(p[1 - j] - p[j]) @ directions[i] > 0.6:
                same.append((old, p))
        action = "repair" if same else "add"
        kinds.append(action)
        support = []
        for radius in (0.65, 1.3):
            mask = (near[i] <= radius) & (abs(directions @ directions[i]) >= 0.965)
            different = families != families[i]
            support.extend(
                [
                    np.log1p(np.count_nonzero(mask) - 1),
                    scores[mask & different].max(initial=0.0),
                    np.sum(mask & different) > 0,
                ]
            )
        prior = (
            25.0 if not same else min(np.linalg.norm(pts[i, 1] - p, axis=1).min() for _, p in same)
        )
        features.append(np.r_[q["x"], action == "repair", min(25.0, prior), *support])
    return kinds, np.array(features, np.float32)


def confidences(raw, graph, g, weights):
    actions, x = describe(raw, graph, g)
    if not raw:
        return []
    probability = field.probabilities(x, weights)
    out = []
    for q, a, p in zip(raw, actions, probability, strict=True):
        out.append(
            dict(
                anchor=q["anchor"],
                points=q["points"],
                action=a,
                endpoint=q["score"],
                outlet=float(p),
                combined=float(np.sqrt(p * q["score"])),
            )
        )
    return out


def draw(basegraph, roof, g, raw, weights, rules):
    choices = confidences(raw, basegraph, g, weights)
    layer = basegraph
    rank = []
    for action in ("repair", "add"):
        rule = rules[action]
        options = sorted(
            ({**q, "score": q[rule["mode"]]} for q in choices if q["action"] == action),
            key=lambda q: -q["score"],
        )
        rank.extend(options)
        if layer is basegraph:
            candidate = field.apply(basegraph, roof, g, options, rule)
            if candidate["lines"] != basegraph["lines"]:
                layer = candidate
    return {**layer, "version": VERSION, "checkpointSha256": field.parent.trial.digest(CARD)}, rank


@lru_cache(maxsize=1)
def config(raw, model_hash, feature_hash, prior_hash):
    cfg = json.loads(raw)
    if (
        cfg["policyCode"] != model_hash
        or cfg["weights"] != feature_hash
        or cfg["parent"] != prior_hash
    ):
        raise ValueError("Endpoint repair policy changed")
    with np.load(WEIGHTS, allow_pickle=False) as p:
        return cfg, dict(p)


def registered():
    return config(
        CARD.read_bytes(),
        field.parent.trial.digest(__file__),
        field.parent.trial.digest(WEIGHTS),
        field.parent.trial.digest(field.CARD),
    )


def predict(image, roof, g):
    cfg, gate = registered()
    location, weights = field.registered()
    if location["releaseCode"] != field.parent.trial.digest(base.__file__) or location[
        "routeCode"
    ] != field.parent.trial.digest(base.routes.__file__):
        raise ValueError("Endpoint generator changed")
    prior = field.parent.predict(image, roof, g)
    raw = base.options(
        image, roof, g, prior, weights, base.load_weights(base.ROUTES, location["routeWeights"])
    )
    graph, _ = draw(prior, roof, g, raw, gate, cfg["rules"])
    return graph
