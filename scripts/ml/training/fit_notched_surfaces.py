"""Edit terminal values of the released trees on the notched-roof fit split."""

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit

from .. import roof_notched_surfaces as model
from ..roof_local_terraces import predict_head
from . import notched_surface_trial as trial
from .small_eave_returns import read


def reached_leaves(x, weights, name):
    roots = weights[name + "_roots"]
    nodes = np.broadcast_to(roots, (len(x), len(roots))).copy()
    rows = np.arange(len(x))[:, None]
    f = weights[name + "_feature"]
    threshold = weights[name + "_threshold"]
    while True:
        col = f[nodes]
        active = col >= 0
        if not active.any():
            return nodes
        nodes = np.where(
            active,
            np.where(
                x[rows, np.maximum(col, 0)] <= threshold[nodes],
                weights[name + "_left"][nodes],
                weights[name + "_right"][nodes],
            ),
            nodes,
        )


def surgery(name, x, y, sample_weight, parent, penalty):
    # Each prediction is a sum of the terminal leaves visited in the existing trees.
    nodes = reached_leaves(x, parent, name)
    width = len(parent[name + "_value"])
    design = sparse.csr_matrix(
        (np.ones(nodes.size), (np.repeat(np.arange(len(y)), nodes.shape[1]), nodes.ravel())),
        shape=(len(y), width),
    )
    ids = np.flatnonzero(np.asarray(design.sum(0)).ravel() >= 5)
    design = design[:, ids]
    base = parent[name + "_bias"][0] + parent[name + "_value"][nodes].sum(1)

    def loss(delta):
        logits = base + design @ delta
        loss = (np.logaddexp(0, logits) - y * logits) @ sample_weight + penalty * (
            delta @ delta
        ) / 2
        grad = design.T @ ((expit(logits) - y) * sample_weight) + penalty * delta
        return loss, grad

    opt = minimize(
        loss,
        np.zeros(len(ids)),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-0.12, 0.12)] * len(ids),
        options={"maxiter": 250, "ftol": 1e-10},
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    keep = np.abs(opt.x) > 1e-6
    return {name + "_leaves": ids[keep], name + "_delta": opt.x[keep]}


def collection(part):
    rows = []
    for f in sorted((trial.WORK / "features" / part).glob("*.npz")):
        with np.load(f) as z:
            if z["eligible"]:
                rows.append(dict(z, id=f.stem))
    return rows


def fit():
    from .notched_surface_corpus import load_split

    card, w = model.parent.registered()
    corpus = read(trial.WORK / "training-corpus.json")
    labels_by_id = {r["id"]: r for r in load_split(corpus, "train")}
    fit = collection("fit")
    routed = {r["id"]: r for r in fit}
    rows = []
    opt = []
    for uid, row in sorted(labels_by_id.items()):
        with np.load(trial.WORK / "optics/fit" / (uid + ".npz")) as z:
            if not z["ok"]:
                continue
            mat = routed[uid]["mat"] if uid in routed else z["mat"]
            rows.append((uid, mat, row["singlePlane"]))
            opt.append(np.r_[z["x"], mat])
    if not set(routed) <= set(labels_by_id):
        raise ValueError("Unknown training annotation")
    ids, mats, truth = zip(*rows, strict=True)
    y = np.asarray(truth, float)
    labels = np.array([labels_by_id[r["id"]]["singlePlane"] for r in fit], float)
    if not np.array_equal(labels, [r["one"] for r in fit]):
        raise ValueError("Feature labels differ from corpus")
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .fit_local_terraces import exported

    optic_model = HistGradientBoostingClassifier(
        max_iter=110,
        max_leaf_nodes=9,
        min_samples_leaf=12,
        l2_regularization=4,
        learning_rate=0.06,
        random_state=347,
        early_stopping=False,
    ).fit(np.stack(opt), y, sample_weight=np.where(y == 1, 2.5, 1.0))
    optics = exported(optic_model, "surface")
    np.savez_compressed(trial.WORK / "surface.npz", **optics)
    layouts = np.stack([r["layout"] for r in fit])
    for penalty in (4.0, 20.0, 80.0):
        delta = surgery("material", np.stack(mats), y, np.where(y == 1, 2.0, 1.0), w, penalty)
        neg = np.array([3.0 if r["matched"] else 1.3 if r["hasSteps"] else 1.0 for r in fit])
        delta.update(
            surgery("layout", layouts, labels, np.where(labels == 1, 2.5, neg), w, penalty)
        )
        np.savez_compressed(trial.WORK / f"edit-{int(penalty)}.npz", **delta)
    print("material fit", len(rows), "layout fit", len(fit), flush=True)


def edited(parent, file):
    w = dict(parent)
    if file is None:
        return w
    with np.load(file) as change:
        for name in ("material", "layout"):
            w[name + "_value"] = parent[name + "_value"].copy()
            w[name + "_value"][change[name + "_leaves"]] += change[name + "_delta"]
    return w


def scores(rows, w):
    mat = np.stack([r["mat"] for r in rows])
    layouts = np.stack([r["layout"] for r in rows])
    return np.column_stack([predict_head(mat, w, "material"), predict_head(layouts, w, "layout")])


if __name__ == "__main__":
    import os

    fit()
    os._exit(0)
