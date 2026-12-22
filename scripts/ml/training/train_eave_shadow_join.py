"""Calibrate a veto for ambiguous seams. No Mooroolbark records or survey test labels."""

from pathlib import Path

import numpy as np
import sklearn
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier

from ..roof_interior_valleys import logits
from . import collect_eave_shadow_join as bank
from .collect_eave_shadow_join import OUT, WORK, digest, read, save
from .train_interior_valleys import export

SEED = 161632
WEIGHTS = OUT / "weights.json"
NAMES = ("context", "combined", "geometry")


def sources():
    return bank.source() | {
        str(p): digest(p)
        for p in [
            Path(__file__),
            Path(logits.__code__.co_filename),
            Path(export.__code__.co_filename),
            OUT / "train.json",
            OUT / "calibration.json",
        ]
    }


def examples(part):
    if part not in ("train", "calibration"):
        raise ValueError("Development only")
    meta = read(OUT / (part + ".json"))
    file = WORK / (part + ".npy")
    if meta["sha"] != digest(file) or meta["source"] != bank.source():
        raise ValueError("Features have changed")
    z = np.load(file)
    z = z[(z[:, 1] > 0.9) & ((z[:, 2] < 0.1) | (z[:, 2] > 0.85))]
    x = z[:, 4:]
    y = z[:, 2] > 0.85
    low = x[:, 22] >= 0.4
    height = z[:, 3] == y
    # Upweight verified same-plane negatives in shade. No historic predictions for fitting.
    weight = (
        np.where(low, 2.0, 1.0)
        * np.where(height, 1.6, 1.0)
        * np.where(low & height & ~y, 2.0, 1.0)
    )
    return x, y, z[:, 0], low, weight, height


def features(x, key):
    if key == "geometry":
        return x[:, :11]
    if key == "context":
        return np.column_stack([x[:, :11], x[:, 98:]])
    if key != "combined":
        raise ValueError(key)
    return x


def load():
    meta = read(WEIGHTS)
    if meta["source"] != sources():
        raise ValueError("Changed fit")
    heads = {}
    for key in NAMES:
        path = OUT / (key + ".npz")
        if digest(path) != meta["models"][key]["sha"]:
            raise ValueError("Weights mismatch")
        heads[key] = dict(np.load(path))
    return heads


def infer(heads, x):
    if x.shape[1] != 159 or not np.isfinite(x).all():
        raise ValueError("Invalid evidence")
    return {n: expit(logits(features(x, n), heads[n])) for n in NAMES}


def counts(scores, y, mask):
    return {
        str(t): [int(np.sum((scores >= t) & mask & flag)) for flag in (y, ~y)]
        for t in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    }


def train():
    x, y, idx, shade, weight, height = examples("train")
    v, t, vi, dim, _, vh = examples("calibration")
    models = {}
    for key in NAMES:
        m = HistGradientBoostingClassifier(
            learning_rate=0.072,
            max_iter=125,
            max_leaf_nodes=12,
            min_samples_leaf=16,
            l2_regularization=3.0,
            early_stopping=False,
            random_state=SEED,
        )
        m.fit(features(x, key), y.astype(int), sample_weight=weight)
        weights = export(m)
        path = OUT / (key + ".npz")
        if not path.exists():
            np.savez_compressed(path, **weights)
        loaded = dict(np.load(path))
        for k in weights:
            np.testing.assert_array_equal(weights[k], loaded[k])
        prob = expit(logits(features(v, key), loaded))
        np.testing.assert_allclose(prob, m.predict_proba(features(v, key))[:, 1], atol=1e-8)
        models[key] = dict(
            sha=digest(path), shade=counts(prob, t, dim), all=counts(prob, t, np.ones_like(dim))
        )
        print(key, models[key]["shade"])

    def pop(y, idx, low, h):
        return dict(
            n=len(y),
            positive=int(y.sum()),
            buildings=len(set(idx)),
            positiveBuildings=len(set(idx[y])),
            shade=int(low.sum()),
            darkPositive=int((y & low).sum()),
            continuousDark=int((~y & low & h).sum()),
            darkBuildings=len(set(idx[low])),
        )

    save(
        WEIGHTS,
        dict(
            seed=SEED,
            source=sources(),
            numpy=np.__version__,
            sklearn=sklearn.__version__,
            train=pop(y, idx, shade, height),
            calibration=pop(t, vi, dim, vh),
            models=models,
        ),
    )
    old = bank.old.infer.fit.load()

    def parent(n):
        return expit(logits(v[:, :98] if n == "level" else v[:, :11], old[n]))

    scored = infer(load(), v)
    print(
        "challenge",
        np.round(
            np.column_stack(
                [
                    t[dim],
                    parent("level")[dim],
                    parent("shape")[dim],
                    *(s[dim] for s in scored.values()),
                ]
            ),
            2,
        ),
    )


if __name__ == "__main__":
    train()
