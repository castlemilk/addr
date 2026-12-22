"""Estimate which physical fold types are present using complete surveys and positive local marks."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import fit_vicmap_fold_rescue as fit
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as trees
from .vicmap_rescue_roofs import OUT


def summary(a):
    base = json.loads(str(a["base"]))
    x = a["x"]
    if not len(x):
        # Empty pools have no editable creases.
        return None
    # Ignore the incumbent rows when computing optical statistics if natural candidates exist.
    n = len(base)
    samples = x[n:] if len(x) > n else x
    keys = [
        0,
        2,
        4,
        5,
        10,
        13,
        14,
        19,
        22,
        23,
        28,
        31,
        33,
        34,
        39,
        40,
        45,
        46,
        48,
        50,
        52,
        54,
        62,
        64,
        66,
        67,
        68,
        69,
    ]
    cols = samples[:, keys]
    values = [np.quantile(cols, q, axis=0) for q in (0.25, 0.65, 0.9, 0.99)]
    for k in fit.model.KINDS:
        lengths = [
            np.linalg.norm(fit.model.path(v)[1] - fit.model.path(v)[0]) * float(a["g"])
            for v in base
            if v["kind"] == k
        ]
        values.append([len(lengths), sum(lengths), max(lengths, default=0.0)])
    return np.concatenate(values)


def example(job):
    k, r = job
    if k not in ("fit", "added-fit", "earlier", "ch-fit"):
        raise ValueError("Surface labels must come from fitting roofs")
    a = fit.pack(k, r)
    x = summary(a)
    if x is None:
        return None
    kinds = {m["kind"] for m in fit.field.labels(k, r)} & set(fit.model.KINDS)
    targets = [bool(kinds)] + [v in kinds for v in fit.model.KINDS]
    # Unmarked types on a partial local roof are unknown.
    return r["id"], x, [int(y) if y or k == "ch-fit" else -1 for y in targets]


def train():
    with ProcessPoolExecutor(5) as pool:
        rows = [
            r for r in pool.map(example, fit.roofs.enroll()["fit"], chunksize=3) if r is not None
        ]
    x = np.vstack([r[1] for r in rows])
    y = np.array([r[2] for r in rows])
    weights = {}
    counts = {}
    for i, name in enumerate(("roof", *fit.model.KINDS)):
        known = y[:, i] >= 0
        ct = HistGradientBoostingClassifier(
            max_depth=3,
            max_leaf_nodes=6,
            max_iter=70,
            learning_rate=0.065,
            min_samples_leaf=10,
            l2_regularization=1.8,
            early_stopping=False,
            random_state=998 + i,
        ).fit(x[known], y[known, i])
        w = trees.export(ct)
        if list(ct.classes_) != [0, 1] or not np.allclose(
            1 / (1 + np.exp(-trees.endpoint_score(w, x[:12]))), ct.predict_proba(x[:12])[:, 1]
        ):
            raise ValueError("Cannot reproduce roof-level weights")
        weights.update({name + "_" + k: v for k, v in w.items()})
        counts[name] = dict(known=int(known.sum()), positive=int((y[:, i] == 1).sum()))
    np.savez_compressed(OUT / "surface-weights.npz", **weights)
    corpus.save(
        OUT / "surface-training.json",
        dict(
            source=old.sha(Path(__file__)),
            weights=old.sha(OUT / "surface-weights.npz"),
            features=fit.feature_signature(),
            roofs=[r[0] for r in rows],
            counts=counts,
        ),
    )
    print("Surface supervision", counts, flush=True)


@lru_cache(maxsize=1)
def weights():
    doc = json.loads((OUT / "surface-training.json").read_bytes())
    target = OUT / "surface-weights.npz"
    if (
        old.sha(target) != doc["weights"]
        or doc["source"] != old.sha(Path(__file__))
        or doc["features"] != fit.feature_signature()
    ):
        raise ValueError("Changed roof model")
    with np.load(target, allow_pickle=False) as w:
        return {
            n: {k[len(n) + 1 :]: w[k] for k in w.files if k.startswith(n + "_")}
            for n in ("roof", *fit.model.KINDS)
        }


def scores(a):
    features = summary(a)
    if features is None:
        return {n: 1.0 for n in ("roof", *fit.model.KINDS)}
    return {
        n: float(1 / (1 + np.exp(-trees.endpoint_score(w, features[None])[0])))
        for n, w in weights().items()
    }


if __name__ == "__main__":
    train()
