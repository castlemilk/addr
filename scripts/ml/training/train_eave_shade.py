"""Fit level and open-return evidence. No access to local or reserved examples."""

from pathlib import Path

import numpy as np
import sklearn
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier

from ..roof_interior_valleys import logits
from . import collect_eave_shade as data
from .reserve_eave_shade import OUT, WORK, digest, read, save
from .train_interior_valleys import export

TASKS = ("shape", "colour", "level", "corner")
WEIGHTS = OUT / "weights.json"


def signature():
    return {
        str(f): digest(f)
        for f in (
            Path(__file__),
            Path(logits.__code__.co_filename),
            Path(export.__code__.co_filename),
            OUT / "train.json",
            OUT / "calibration.json",
        )
    } | data.source()


def table(split):
    if split not in ("train", "calibration"):
        raise ValueError("Not development data")
    f = WORK / (split + ".npz")
    key = read(OUT / (split + ".json"))
    if key["source"] != data.source() or key["sha"] != digest(f):
        raise ValueError("Unverified features")
    return dict(np.load(f))


def examples(rows, name):
    if name == "corner":
        z = rows["corner"]
        z = z[(z[:, 1] < 0.1) | (z[:, 1] > 0.90)]
        # Exclude size features. The positive and negative windows span different distributions.
        x = z[:, 5:]
        truth = z[:, 1] < 0.10
        dark = x[:, 2] >= 0.40
        weight = np.where(dark | (z[:, 2] > 0.25), 2.0, 1.0)
    else:
        z = rows["level"]
        z = z[(z[:, 1] > 0.90) & ((z[:, 2] < 0.10) | (z[:, 2] > 0.85))]
        x = z[:, 4:]
        truth = z[:, 2] > 0.85
        dark = x[:, 22] >= 0.40
        weight = np.where(dark, 2.0, 1.0) * np.where(z[:, 3] == truth.astype(int), 1.5, 1.0)
        if name == "shape":
            x = x[:, :11]
        if name == "colour":
            x = x[:, 11:]
    return x, truth, z[:, 0], dark, weight


def load():
    spec = read(WEIGHTS)
    if spec["source"] != signature():
        raise ValueError("Stale fit")
    models = {}
    for name in TASKS:
        path = OUT / (name + ".npz")
        if digest(path) != spec["tasks"][name]["sha"]:
            raise ValueError("Unverified model")
        models[name] = dict(np.load(path))
    return models


def measure(scores, y):
    return {
        str(c): [int(((scores >= c) & y).sum()), int(((scores >= c) & ~y).sum())]
        for c in (
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.85,
            0.9,
            0.95,
            0.97,
            0.98,
            0.99,
            0.995,
            0.999,
        )
    }


def fit():
    a, b = table("train"), table("calibration")
    result = {}
    for name in TASKS:
        x, y, idx, dark, w = examples(a, name)
        v, t, _, dim, _ = examples(b, name)
        model = HistGradientBoostingClassifier(
            max_iter=120,
            max_leaf_nodes=13,
            min_samples_leaf=18,
            learning_rate=0.075,
            random_state=data.SEED,
            l2_regularization=2.0,
            early_stopping=False,
        )
        model.fit(x, y.astype(int), sample_weight=w)
        weights = export(model)
        path = OUT / (name + ".npz")
        if not path.exists():
            np.savez_compressed(path, **weights)
        saved = dict(np.load(path))
        for k in weights:
            np.testing.assert_array_equal(weights[k], saved[k])
        s = expit(logits(v, saved))
        np.testing.assert_allclose(s, model.predict_proba(v)[:, 1], atol=1e-8)
        record = dict(
            sha=digest(path),
            n=len(y),
            buildings=len(set(idx)),
            positive=int(y.sum()),
            positiveBuildings=len(set(idx[y])),
            dark=int(dark.sum()),
            darkPositive=int((dark & y).sum()),
            validation=len(t),
            target=int(t.sum()),
            darkValidation=int(dim.sum()),
            darkTarget=int(t[dim].sum()),
            all=measure(s, t),
            shade=measure(s[dim], t[dim]),
        )
        result[name] = record
        print(name, record["all"], record["shade"], flush=True)
    save(
        WEIGHTS,
        dict(
            tasks=result,
            source=signature(),
            seed=data.SEED,
            numpy=np.__version__,
            sklearn=sklearn.__version__,
        ),
    )


if __name__ == "__main__":
    fit()
