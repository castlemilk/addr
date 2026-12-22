"""Compare a full wing junction with individual channel edits on the original roof graph."""

import json
from functools import lru_cache

import numpy as np

from . import roof_channel_pixels as optical
from . import roof_gable_channels as gables
from . import roof_wing_channels as channels

parent_shape = channels.previous
parent, DIGEST = channels.parent, channels.DIGEST
VERSION = "roof-wing-layouts-v48"
CARD = channels.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")


def signature():
    return dict(
        engine=DIGEST(__file__),
        channel=DIGEST(channels.CARD),
        geometry=DIGEST(gables.__file__),
        crop=DIGEST(optical.__file__),
        pixels=DIGEST(optical.IMAGE),
        layouts=DIGEST(WEIGHTS),
    )


def registered():
    channels.registered()
    card = json.loads(CARD.read_bytes())
    if card["version"] != VERSION or card["sha256"] != signature():
        raise ValueError("Wing model checkpoint has changed")
    return card


@lru_cache(maxsize=2)
def layouts(digest):
    if DIGEST(WEIGHTS) != digest:
        raise ValueError("Gable weights have changed")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        return {
            m: {k[len(m) + 1 :]: f[k] for k in f if k.startswith(m + "_")}
            for m in ("aerial", "measured")
        }


def combine(pr, px, fraction):
    if not fraction:
        return pr
    return (1 - fraction) * pr + fraction * px[:, [1, 2]]


def merits(x, head):
    estimates = parent_shape.estimates(x, head).reshape(-1, 3, 4) / np.array([1, 1, 0.14, 0.65])
    reward = estimates @ np.array([3.5, -2.8, 0.115, 0.55])
    return reward.sum(1) + 1.8 * reward[:, 2]


def valid(graph, roof, g):
    flattened = [part for q in graph["lines"] for part in q.get("faceSpans", [q])]
    return parent_shape.valid_layout({**graph, "lines": flattened}, roof, g)


def revise(im, roof, g, base, surface=None):
    card = registered()
    obs = channels.Evidence(im, roof, g, surface)
    mode = "aerial" if obs.profile.height is None else "measured"
    policy = card["policy"][mode]
    graph = base
    changes = []
    threshold = policy["gable"]
    if threshold is not None:
        options = list(gables.layouts(roof, g))
        if options:
            x = [gables.attributes(obs, layout, base) for layout in options]
            scores = merits(x, layouts(card["sha256"]["layouts"])[mode])
            for i in np.argsort(-scores, kind="stable"):
                if scores[i] < threshold:
                    break
                proposed = gables.drawing(roof, g, base, options[i])
                if proposed is not None and valid(proposed, roof, g):
                    graph = {
                        **proposed,
                        "jointLayout": "projecting-gable",
                        "fittedShape": "projecting-gable",
                        "wingRepair": [],
                        "deferredValleys": 0,
                    }
                    changes = ["gable"]
                    break
    if not changes and any(c is not None for c in policy["actions"].values()):
        rows, recess = channels.geometry.proposals(obs, base)
        if rows:
            x = channels.features(obs, rows, recess, base)
            tree = channels.heads(channels.registered()["sha256"]["weights"])[mode]
            pred = parent_shape.estimates(x, tree)
            frac = policy["pixels"]
            if frac:
                patches = optical.Crops(im, roof, g).patches([q["points"] for q in rows])
                pred = combine(pred, optical.predict(patches, card["sha256"]["pixels"]), frac)
            graph, steps = channels.apply(
                base, rows, channels.actions(rows, pred), policy["actions"], g
            )
            if steps and valid(graph, roof, g):
                changes = [a for a, _ in steps]
            else:
                graph = base
    return {**graph, "wingChannels": changes, "version": VERSION, "checkpointSha256": DIGEST(CARD)}


def predict(im, roof, g, surface=None):
    return revise(im, roof, g, parent_shape.predict(im, roof, g, surface), surface)


def complete(im, roof, g, field, previous_graph, base, surface=None):
    return revise(
        im,
        roof,
        g,
        parent_shape.complete(im, roof, g, field, previous_graph, base, surface),
        surface,
    )
