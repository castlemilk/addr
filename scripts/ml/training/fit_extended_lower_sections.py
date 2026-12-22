"""Train a verifier on the additional components and difficult intact controls."""

from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import extra_lower_sections as more
from .collect_lower_sections import WORK, digest, labels, load, read, roof, write
from .select_patch_support import infer
from .train_interior_valleys import export


def train():
    meta = read(WORK / "additional.json")
    if (
        meta["sha"] != digest(WORK / "additional.npz")
        or meta["source"] != digest(Path(more.__file__))
        or meta["features"] != digest(Path(roof.__file__))
    ):
        raise ValueError("Changed extra data")
    rows, x = load("train")
    p, r = labels("train", rows).T
    stacked = np.repeat([s["kind"] == "level" for s in rows], [s["count"] for s in rows])
    rng = np.random.default_rng(56139)
    # Include strong candidates even on already complete buildings, and sample the rest.
    keep = stacked | (x[:, 9] > 0.6) & (x[:, 21] > 0.35) | (rng.random(len(x)) < 0.12)
    with np.load(WORK / "additional.npz") as pack:
        a, b, t = pack["y"].T
        X = np.vstack([x[keep], pack["x"]])
        P = np.r_[p[keep], a]
        R = np.r_[r[keep], b]
        level = np.r_[stacked[keep], t == 0]
    _, z = load("calibration")
    print("extended", X.shape, len(z))
    for name, target, mask, seed in (
        ("surface", (P > 0.79) & (R > 0.33), np.ones(len(X), bool), 6331),
        ("coverage", (P >= 0.70) & (R >= 0.64), level, 9381),
    ):
        h = HistGradientBoostingClassifier(
            max_iter=155,
            max_leaf_nodes=16,
            min_samples_leaf=26,
            l2_regularization=3,
            learning_rate=0.09,
            early_stopping=False,
            random_state=seed,
        )
        h.fit(X[mask], target[mask], sample_weight=np.where(target[mask], 7.0, 1.0))
        path = WORK / (name + ".npz")
        np.savez_compressed(path, **export(h))
        with np.load(path) as ck:
            score = infer(z, dict(ck))
        np.testing.assert_allclose(score, h.predict_proba(z)[:, 1], atol=1e-7)
        np.save(WORK / (name + ".npy"), score)
        print(name, sum(target[mask]), sum(mask))
        write(
            WORK / (name + ".json"),
            dict(
                positive=int(sum(target[mask])),
                examples=int(sum(mask)),
                weights=digest(path),
                source=digest(Path(__file__)),
                extra=meta["sha"],
            ),
        )


if __name__ == "__main__":
    train()
