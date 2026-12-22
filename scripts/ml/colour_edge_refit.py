"""Compare two independent, straight colour fits for an already corroborated roof branch."""

import hashlib
from functools import cache

import numpy as np

from . import colour_edge_junctions as junctions
from . import wing_crease_agreement as agreement
from . import wing_crease_fit as fit
from .roof_shape_model import estimates


def pair(seed, ctx, weights):
    paths, x = fit.alternatives(seed, ctx.readers, ctx.shape)
    if not len(paths) or not np.allclose(paths[0], seed):
        return None
    card, old = fit.registered()
    _, ranks = fit.choose(paths, x, old)
    event = agreement.evidence(paths, x, ranks)
    prior = agreement.decide(event, ranks, card["improvement"], card.get("agreement"))
    colour = event[1]
    if prior == colour or not colour:
        return None
    a, b = paths[[prior, colour]]
    errors = np.linalg.norm(a - b, axis=1)
    if errors.max() > min(1.30, 0.32 * np.linalg.norm(b[1] - b[0])) or event[2] > 12:
        return None
    z = estimates(ctx.describe(paths[[prior, colour]]), weights)
    idx = [0, 1, 3, 4, 6, 7, 9, 13, 14, 15, 18, 19, 20, 21, 25, 28]
    features = np.r_[
        errors.min(),
        errors.max(),
        event[2:],
        ranks[prior],
        ranks[colour],
        z[0],
        z[1],
        z[1] - z[0],
        x[prior, idx],
        x[colour, idx] - x[prior, idx],
    ].astype("f4")
    return a, b, features


@cache
def registered():
    card = junctions.registered()[0]
    path = junctions.MODEL.with_name(junctions.VERSION + "-placement.npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != card["placementWeights"]:
        raise ValueError("Unregistered two-junction placement model")
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


@cache
def natural_weights():
    card = junctions.registered()[0]
    path = junctions.MODEL.with_name(junctions.VERSION + "-natural-stops.npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != card["naturalWeights"]:
        raise ValueError("Unregistered natural junction weights")
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def prefer(x, weights):
    gains = estimates(np.atleast_2d(x), weights)
    # Paired improvement on the *worse* endpoint is the primary learning target.
    return 0.54 * gains[:, 0] + 0.19 * gains[:, 1] + 0.17 * gains[:, 2] + 0.10 * gains[:, 3]


def junction_pairs(prior, colour, x, initial):
    axis = (prior[1] - prior[0]) / np.linalg.norm(prior[1] - prior[0])
    longitudinal = prior + ((colour - prior) @ axis)[:, None] * axis
    # Separate changed bearing from two different physical stops. Each alternative still
    # draws one straight segment. A confident stop can improve while the other stays anchored.
    choices = np.stack(
        [
            colour,
            longitudinal,
            [longitudinal[0], prior[1]],
            [prior[0], longitudinal[1]],
            [colour[0], prior[1]],
            [prior[0], colour[1]],
        ]
    )
    features = []
    for j, p in enumerate(choices):
        delta = p - prior
        features.append(
            np.r_[x, initial, np.eye(6)[j], (delta @ axis), np.linalg.norm(delta, axis=1)]
        )
    return choices, np.asarray(features)


def best_pair(values, mode):
    # A marginal angle decision can still use the two photographed stops along the old bearing.
    gains = values.copy()
    if mode == "along":
        gains[[0, 4, 5]] = -np.inf
    return int(gains.argmax())


def resolve(graph, previous, legacy, outline, g, views, weights, head, cutoff):
    links = previous.get("confirmedWingCreases", {}).get("changes", [])
    if not links:
        return graph
    old, new, ancestor = map(junctions.branches, (previous, graph, legacy))
    ctx = junctions.Evidence(outline, g, views)
    result = graph
    changes = []
    for link in links:
        q = old.get(link["line"])
        seed = ancestor.get(link["parent"])
        if not q or not seed or junctions.wings.protected(q):
            continue
        previous_path = np.array(q["points"]) * g
        current = next(
            (
                p
                for p in new.values()
                if min(
                    np.linalg.norm(np.array(p["points"]) * g - s, axis=1).max()
                    for s in (previous_path, previous_path[::-1])
                )
                < 0.28
            ),
            None,
        )
        if current is None:
            continue
        trial = pair(np.array(seed["points"]) * g, ctx, weights)
        if trial is None:
            continue
        prior, colour, x = trial
        if (
            min(
                np.linalg.norm(prior - s, axis=1).max()
                for s in (previous_path, previous_path[::-1])
            )
            > 0.32
        ):
            continue
        choices, features = junction_pairs(prior, colour, x, prefer(x, head)[0])
        scores = prefer(features, natural_weights())
        j = best_pair(scores, junctions.registered()[0]["placementMode"])
        if scores[j] < cutoff:
            continue
        updated = junctions.refit_existing(result, outline, g, current["id"], choices[j])
        if updated is not None:
            result = updated
            changes.append(current["id"])
    if changes:
        return {**result, "twoStopColourFit": dict(lines=changes)}
    return graph
