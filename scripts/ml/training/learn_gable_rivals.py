"""Learn which neighbouring ridge centre and stop is an improvement on the same roof."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from . import learn_joined_gables as fit

model, data, old = fit.model, fit.data, fit.old


def accuracy(p, truth, near_truth, labels):
    best = np.zeros(len(p))
    for a, b in zip(near_truth, truth, strict=True):
        a, b = np.asarray(a), np.asarray(b)
        u = model.geo.unit(b[1] - b[0])
        n = model.geo.normal(u)
        side = abs((p[:, 1] - b) @ n).max(1)
        se = np.linalg.norm(p[:, 0, 0] - a[0], axis=1)
        fe = np.linalg.norm(p[:, 1, 1] - b[1], axis=1)
        wall = np.linalg.norm(p[:, 1, 0] - b[0], axis=1)
        c = (
            0.29 * np.exp(-side / 0.48)
            + 0.16 * np.exp(-se / 1.30)
            + 0.25 * np.exp(-fe / 1.15)
            + 0.10 * np.exp(-wall / 0.50)
        )
        best = np.maximum(best, c * np.exp(-np.maximum(side - 1.1, 0) * 2))
    return best + 0.13 * labels[:, 0] + 0.07 * labels[:, 3]


def fit_relative():
    rows, ds = fit.packed("train")
    x = []
    y = []
    weights = []
    n = 0
    rng = np.random.default_rng(78757)
    pairs = set()
    for r in rows:
        stop = n + r["n"]
        if stop > n:
            p = model.Pool(ds["paths"][n:stop], ds["x"][n:stop], ds["prior"][n:stop], 0)
            ref = model.rivals(p)
            q = accuracy(p.paths, r["truth"], r["sourceTruth"], ds["y"][n:stop])
            dy = q - q[ref]
            possible = np.flatnonzero(ref != np.arange(len(ref)))
            keep = []
            for group, size in (
                (possible[dy[possible] > 0.08], 42),
                (possible[dy[possible] < -0.08], 42),
                (possible[abs(dy[possible]) <= 0.08], 22),
            ):
                keep.extend(rng.choice(group, min(size, len(group)), replace=False).tolist())
            if keep:
                pairs.add(tuple(sorted([r["source"], r["peer"]])))
                x.append(model.differences(p, ref)[keep])
                y.append(dy[keep])
                weights.extend([1 / np.sqrt(len(keep))] * len(keep))
        n = stop
    x = np.concatenate(x)
    y = np.concatenate(y)
    w = np.array(weights)
    w /= w.mean()
    tree = HistGradientBoostingRegressor(
        max_iter=170,
        learning_rate=0.065,
        max_depth=4,
        max_leaf_nodes=13,
        min_samples_leaf=22,
        l2_regularization=3,
        early_stopping=False,
        random_state=78933,
    )
    tree.fit(x, y, sample_weight=w)
    head = fit.old_fit.fit.previous.prior.trees.export(tree)
    if not np.allclose(
        model.geo.base.core.parent.endpoint_score(head, x[::17]), tree.predict(x[::17]), atol=1e-7
    ):
        raise ValueError("Changed pairwise weights")
    file = data.OUT / "rivals.npz"
    np.savez_compressed(file, **head)
    old.corpus.save(
        data.OUT / "rivals.json",
        dict(
            sha256=data.sha(file),
            examples=len(y),
            pairs=len(pairs),
            field=data.sha(data.OUT / "gable-field.npz"),
        ),
    )
    print("Learned", len(y), "comparisons on", len(pairs), "adjoining pairs", flush=True)


if __name__ == "__main__":
    fit_relative()
