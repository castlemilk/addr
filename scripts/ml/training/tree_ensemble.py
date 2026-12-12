"""Portable gradient-boosted tree weights for the local aerial height models."""

import numpy as np


def export(learner):
    trees = [p.nodes for stage in learner._predictors for p in stage]
    n = max(map(len, trees))
    out = dict(bias=learner._baseline_prediction.reshape(-1), depth=np.array(6))
    for name, key, dt in [
        ("feature", "feature_idx", "int16"),
        ("left", "left", "int16"),
        ("right", "right", "int16"),
        ("threshold", "num_threshold", "float64"),
        ("value", "value", "float64"),
    ]:
        out[name] = np.zeros((len(trees), n), dt)
        for i, t in enumerate(trees):
            a = t[key].astype(dt)
            if name == "feature":
                a[t["is_leaf"] > 0] = -1
            out[name][i, : len(t)] = a
    return out


def predict(weights, x):
    result = np.full(len(x), weights["bias"][0], float)
    idx = np.arange(len(x))
    for f, t, left, right, value in zip(
        *(weights[n] for n in ("feature", "threshold", "left", "right", "value")), strict=True
    ):
        node = np.zeros(len(x), int)
        for _ in range(int(weights["depth"])):
            col = f[node]
            active = idx[col >= 0]
            if not len(active):
                break
            cur = node[active]
            node[active] = np.where(x[active, col[active]] <= t[cur], left[cur], right[cur])
        result += value[node]
    return result
