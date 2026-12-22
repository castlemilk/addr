"""Portable tree ensembles. Only training needs scikit-learn."""

import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np

VERSION = "roof-form-and-terraces-v1"
CARD = Path(__file__).parent / "data/fold-model" / (VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")


@cache
def registered():
    content = CARD.read_bytes()
    card = json.loads(content)
    if (
        card["version"] != VERSION
        or hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != card["weightsSha256"]
    ):
        raise ValueError("The roof-family weights do not match the model card")
    card["releaseSha256"] = hashlib.sha256(content).hexdigest()
    with np.load(WEIGHTS, allow_pickle=False) as pack:
        return card, {k: pack[k] for k in pack.files}


def probabilities(name, x, weights):
    x = np.atleast_2d(x)
    feature, threshold, left, right, votes, roots = (
        weights[name + "_" + k]
        for k in ("features", "thresholds", "left", "right", "votes", "roots")
    )
    nodes = np.broadcast_to(roots, (len(x), len(roots))).copy()
    batch = np.arange(len(x))[:, None]
    while True:
        test = feature[nodes]
        branch = test >= 0
        if not branch.any():
            break
        next_node = np.where(x[batch, test.clip(0)] <= threshold[nodes], left[nodes], right[nodes])
        nodes = np.where(branch, next_node, nodes)
    return votes[nodes].mean(axis=1)
