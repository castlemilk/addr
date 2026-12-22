"""Keep one observed aerial stroke when two same-role traces describe the same extent."""

import json
from functools import lru_cache

import numpy as np

from . import roof_fold_refinement as previous

VERSION = "roof-fold-refinement-v46-1"
CARD = previous.CARD.with_name(VERSION + ".json")
DIGEST = previous.DIGEST
parent = previous.parent


def signature():
    return dict(
        engine=DIGEST(__file__),
        previous=DIGEST(previous.CARD),
        pairWeights=DIGEST(previous.PAIR_WEIGHTS),
    )


@lru_cache(maxsize=2)
def _rules(raw, stamp):
    card = json.loads(raw)
    if card["version"] != VERSION or card["sha256"] != dict(stamp):
        raise ValueError("Aerial fold release changed")
    return card["aerial"]


def registered():
    previous.registered()
    return _rules(CARD.read_bytes(), tuple(signature().items()))


def overlap(drop, kept, g):
    path = np.asarray(drop["points"]) * g
    other = np.asarray(kept["points"]) * g
    d = other[1] - other[0]
    size = np.linalg.norm(d)
    if size < 0.01:
        return np.inf, np.inf, np.inf
    tangent = d / size
    t = (path - other[0]) @ tangent
    normal = tangent[::-1] * [-1, 1]
    return (
        float(max(abs((path - other[0]) @ normal))),
        float(max(0.0, -t.min(), t.max() - size)),
        float(np.linalg.norm(path[1] - path[0]) / size),
    )


def supported(graph, offers, g, rule):
    by_id = {q["id"]: q for q in graph["lines"]}
    good = []
    for act, s, m, q in offers:
        if act != "pair" or s < rule["score"]:
            continue
        mate = by_id.get(q["pairedWith"])
        if not mate or mate["kind"] != q["kind"]:
            continue
        separation, extension, ratio = overlap(q, mate, g)
        if (
            separation <= rule["separation"]
            and extension <= rule["extension"]
            and rule["minRatio"] <= ratio <= 1.01
        ):
            good.append((act, s, m, q))
    return good


def refine(im, roof, g, base, surface=None):
    policy = registered()
    graph = base
    n = 0
    if surface is None and previous.pairs.pairs(base, g):
        _, weights = previous.registered()
        obs, _, heads = previous.inputs(im, roof, g, None, weights)
        pairs = previous.pairs.offers(
            obs, base, heads["fold"], previous.pair_heads(DIGEST(previous.PAIR_WEIGHTS))["aerial"]
        )
        kept = supported(base, pairs, g, policy)
        if kept:
            graph, _, _ = previous.assign_roles(base, kept, dict(pair=0.0, margin=0.0))
            n = len(base["lines"]) - len(graph["lines"])
    return {
        **graph,
        "version": VERSION,
        "checkpointSha256": DIGEST(CARD),
        "aerialDuplicatesRemoved": n,
        "faceAudit": {
            **graph.get("faceAudit", {}),
            "uncertainBoundaries": len(graph.get("visibleSeams", [])),
        },
    }


def revise(im, roof, g, base, surface=None):
    return refine(im, roof, g, previous.revise(im, roof, g, base, surface), surface)


def predict(im, roof, g, surface=None):
    return refine(im, roof, g, previous.predict(im, roof, g, surface), surface)


def complete(im, roof, g, field, previous_graph, base, surface=None):
    return refine(
        im, roof, g, previous.complete(im, roof, g, field, previous_graph, base, surface), surface
    )
