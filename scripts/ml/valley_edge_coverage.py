"""Score a geometric branch independently of whether an older drawing already contains it."""

import json
from functools import lru_cache

import numpy as np
from shapely.geometry import Polygon

from . import valley_edge_junction as first

VERSION = "valley-edge-coverage-v36.1"
CARD = first.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")


def scores(x, weights):
    if not len(x):
        return np.empty(0)

    def head(key):
        return first.probabilities(
            x, {k[len(key) + 1 :]: v for k, v in weights.items() if k.startswith(key + "_")}
        )

    # Classify the photographed route first, then resolve its relationship to the old stroke.
    return head("valley") * (0.65 + 0.35 * head("span"))


@lru_cache(maxsize=1)
def load(card, code, weights, prior):
    cfg = json.loads(card)
    if (cfg["version"], cfg["code"], cfg["weights"], cfg["previous"]) != (
        VERSION,
        code,
        weights,
        prior,
    ):
        raise ValueError("Coverage checkpoint changed")
    with np.load(WEIGHTS, allow_pickle=False) as archive:
        return cfg, dict(archive)


def registered():
    first.registered()
    return load(
        CARD.read_bytes(), first.digest(__file__), first.digest(WEIGHTS), first.digest(first.CARD)
    )


def compute(im, roof, g, graph, *, compare=False):
    cfg, w = registered()
    chip, origin, step = first.roof_chip(im, roof, g)

    def local(p):
        return ((np.asarray(p) - origin) / step).tolist()

    poly = Polygon(local(roof.exterior.coords), [local(r.coords) for r in roof.interiors])
    lines = [{**q, "points": local(q["points"])} for q in graph["lines"]]
    opts, x = first.bank(
        chip,
        poly,
        g * step,
        lines,
        [local(q["point"]) for q in graph["apexes"]],
        first.field.fields(chip, first.NETWORK),
    )
    if opts:
        surface = first.baseline.parent.Surface(im, roof, g, graph)
        x = first.native_features(x, opts, surface, origin, step)
    opts, confidence = first.reviewed_scores(chip, opts, g * step, scores(x, w), lines, poly)
    picked = first.choose(opts, confidence, cfg["rules"], g * step)
    native = [
        {**q, "points": (np.asarray(q["points"]) * step + origin).tolist(), "score": float(c)}
        for q, c in zip(opts, confidence, strict=True)
    ]
    layer = first.apply(graph, roof, g, [native[i] for i in picked])
    edited = {q["id"] for q in layer["valleyEdgeChanges"]}
    layer = {
        **layer,
        "version": VERSION,
        "checkpointSha256": first.digest(CARD),
        "lines": [{**q, "source": VERSION} if q["id"] in edited else q for q in layer["lines"]],
    }
    return (layer, native) if compare else layer


def predict(im, roof, g):
    return compute(im, roof, g, first.baseline.predict(im, roof, g))
