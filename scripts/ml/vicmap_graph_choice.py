"""Choose a complete candidate roof graph using learned evidence about the roof as a whole."""

import numpy as np

from . import vicmap_fold_support as support
from . import vicmap_junction_folds as junction

ARMS = ("swiss", "bounded", "wide")


def descriptors(graphs, g):
    """All quantities can be measured before a reference drawing exists."""
    x = []
    for key in ARMS:
        graph = graphs[key]
        paths = [np.asarray([m["points"][0], m["points"][-1]]) for m in graph]
        lengths = [np.linalg.norm(p[0] - p[1]) * g for p in paths]
        joins = sum(
            any(
                i != j and np.linalg.norm(other - end, axis=1).min() * g < 0.4
                for j, other in enumerate(paths)
            )
            for i, line in enumerate(paths)
            for end in line
        )
        pairs = [(a, b) for i, a in enumerate(paths) for b in paths[:i]]
        duplicates = sum(support.overlaps(a, b, 0.45 / g) for a, b in pairs)
        clashes = sum(junction.conflicts(a, b, g) for a, b in pairs)
        n = len(paths)
        x.extend(
            [
                n,
                sum(lengths),
                np.median(lengths) if n else 0,
                joins / max(1, 2 * n),
                duplicates / max(1, n),
                clashes / max(1, n),
            ]
        )
    return np.asarray(x, float)


def choose(card, descriptors):
    i = 0
    while card["left"][i] >= 0:
        go_left = descriptors[card["feature"][i]] <= card["threshold"][i]
        i = card["left"][i] if go_left else card["right"][i]
    return ARMS[int(np.argmax(card["advantages"][i]))]
