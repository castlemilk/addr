"""Select an observed, connected roof shape against the current model drawing."""

import json
from functools import lru_cache

import numpy as np
from shapely import union_all
from shapely.geometry import LineString, Polygon

from . import roof_fold_release as previous
from . import roof_shape_candidates as shapes
from . import roof_shape_image as optical
from . import roof_shape_seams as seams

VERSION = "roof-shapes-v47"
CARD = previous.CARD.with_name(VERSION + ".json")
WEIGHTS = previous.CARD.with_name(VERSION + ".npz")
DIGEST, parent = previous.DIGEST, previous.parent


def signature():
    return dict(
        engine=DIGEST(__file__),
        geometry=DIGEST(shapes.__file__),
        observations=DIGEST(shapes.observed.__file__),
        imageFeatures=DIGEST(optical.__file__),
        imageWeights=DIGEST(optical.IMAGE),
        imageRanker=DIGEST(optical.RANK),
        seamFeatures=DIGEST(seams.__file__),
        seamWeights=DIGEST(seams.WEIGHTS),
        previous=DIGEST(previous.CARD),
        weights=DIGEST(WEIGHTS),
    )


@lru_cache(maxsize=2)
def load(weights_hash):
    if weights_hash != DIGEST(WEIGHTS):
        raise ValueError("Shape weights changed")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        return {
            mode: {k.removeprefix(mode + "_"): f[k] for k in f if k.startswith(mode + "_")}
            for mode in ("aerial", "measured")
        }


def registered():
    previous.registered()
    card = json.loads(CARD.read_bytes())
    if card["version"] != VERSION or card["sha256"] != signature():
        raise ValueError("Unregistered shape model or weights")
    return load(card["sha256"]["weights"]), card


@lru_cache(maxsize=2)
def residual_head(path, weight_hash):
    if weight_hash != DIGEST(path):
        raise ValueError("Aerial shape selector changed")
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f}


def estimates(matrix, head):
    x = np.asarray(matrix, dtype=np.float32)
    nodes = np.tile(head["roots"], (len(x), 1))
    index = np.arange(len(x))[:, None]
    for _ in range(int(head["depth"]) + 1):
        features = head["features"][nodes]
        end = features < 0
        if end.all():
            break
        go_left = x[index, np.maximum(features, 0)] <= head["threshold"][nodes]
        nodes = np.where(end, nodes, np.where(go_left, head["left"][nodes], head["right"][nodes]))
    return head["values"][nodes].mean(axis=1)


def merit(pred):
    hit, extra, length, full = np.asarray(pred).T
    return 2.8 * hit - 1.05 * extra + 0.13 * length + 0.40 * full


def choose(options, predictions, policy):
    if not len(options):
        return None
    scores = merit(predictions)
    allowed = [
        i
        for i, (name, *_) in enumerate(options)
        if policy[name] is not None and scores[i] >= policy[name]
    ]
    return max(allowed, key=lambda i: scores[i]) if allowed else None


def inputs(im, roof, g, base, surface=None):
    if not shapes.available(base):
        return "aerial" if surface is None else "measured", []
    _, weights = previous.previous.registered()
    obs, mode, heads = previous.previous.inputs(im, roof, g, surface, weights)
    return mode, shapes.alternatives(obs, base, heads["fold"], im, surface)


def valid_layout(graph, roof, g):
    faces = {q["id"]: Polygon(q["ring"], q["holes"]) for q in graph["roofFaces"]}
    if not faces or not all(f.is_valid and not f.is_empty for f in faces.values()):
        return False
    union = union_all(list(faces.values()))
    area_error = union.symmetric_difference(roof).area + abs(
        sum(f.area for f in faces.values()) - union.area
    )
    if area_error * g * g > 0.005:
        return False
    borders = {k: f.boundary.buffer(0.025 / g) for k, f in faces.items()}
    for q in graph["lines"]:
        neighbors = q.get("faces") or []
        edge = LineString(q["points"])
        if len(neighbors) != 2 or len(set(neighbors)) != 2 or edge.length == 0:
            return False
        if any(
            k not in borders or edge.intersection(borders[k]).length < 0.99 * edge.length
            for k in neighbors
        ):
            return False
    return True


def revise(im, roof, g, base, surface=None):
    heads, card = registered()
    policy = card["policy"]
    image_enabled = any(cut is not None for cut in card["imagePolicy"].values())
    selected = None
    mode = "aerial" if surface is None else "measured"
    options = []
    if (
        surface is not None
        or image_enabled
        or any(v is not None for v in policy["aerial"].values())
    ):
        mode, options = inputs(im, roof, g, base, surface)
        if mode == "aerial" and image_enabled:
            options = optical.feature_options(
                im, roof, g, base, options, card["sha256"]["imageWeights"]
            )
            rules, head = (
                card["imagePolicy"],
                residual_head(optical.RANK, card["sha256"]["imageRanker"]),
            )
        else:
            rules, head = policy[mode], heads[mode]
        if options:
            pred = estimates([x for _, _, x in options], head)
            selected = choose(options, pred, rules)
    graph, family = base, None
    if selected is not None:
        family, drawing, _ = options[selected]
        graph = {
            **base,
            **drawing,
            "visibleSeams": drawing.get("visibleSeams", []),
            "jointLayout": family,
            "wingRepair": [],
            "deferredValleys": 0,
            "faceAudit": {
                **base.get("faceAudit", {}),
                "uncertainBoundaries": len(drawing.get("visibleSeams", [])),
                "openFolds": 0,
                "status": "segmented" if len(drawing["roofFaces"]) > 1 else "single_region",
            },
        }
    if (
        selected is None
        and mode == "aerial"
        and any(v is not None for v in card["seamPolicy"].values())
    ):
        records, x = seams.records(im, roof, g, graph, card["sha256"]["imageWeights"])
        if records:
            predictions = estimates(x, residual_head(seams.WEIGHTS, card["sha256"]["seamWeights"]))
            revised = seams.apply(
                graph, seams.possibilities(records, predictions), card["seamPolicy"]
            )
            if revised is not graph:
                family = "aerial-seams"
                graph = {
                    **revised,
                    "faceAudit": {
                        **revised.get("faceAudit", {}),
                        "uncertainBoundaries": len(revised.get("visibleSeams", [])),
                    },
                }
    if family is not None and not valid_layout(graph, roof, g):
        graph, family = base, None
    return {
        **graph,
        "version": VERSION,
        "checkpointSha256": DIGEST(CARD),
        "fittedShape": family,
        "status": "roof shape comparison",
    }


def predict(im, roof, g, surface=None):
    return revise(im, roof, g, previous.predict(im, roof, g, surface), surface)


def complete(im, roof, g, field, previous_graph, base, surface=None):
    return revise(
        im, roof, g, previous.complete(im, roof, g, field, previous_graph, base, surface), surface
    )
