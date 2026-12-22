"""Train on the measured effect of an edit to a roof graph, including support it would remove."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from . import fit_vicmap_fold_rescue as fit
from . import vicmap_rescue_moves as bank
from . import vicmap_rescue_roofs as roofs
from .vicmap_rescue_roofs import OUT


def assigned(matrix):
    if not matrix.size:
        return 0
    k, j = linear_sum_assignment(matrix, maximize=True)
    return int(matrix[k, j].sum())


def outcomes(marks, base, actions, g):
    target = [q for q in marks if q["kind"] in fit.model.KINDS and len(q["points"]) == 2]
    shapes = base + [q["after"] for q in actions]
    n = len(base)
    p = np.asarray([fit.model.path(q) for q in shapes]) * g
    sizes, axes = fit.model.axes(p)
    t = np.asarray([fit.model.path(q) for q in target]).reshape(-1, 2, 2) * g
    lengths, dirs = fit.model.axes(t)
    kinds = np.asarray([q["kind"] for q in shapes])
    hits = np.zeros((len(target), len(p)), np.int8)
    full = np.zeros_like(hits)
    geometry = np.zeros_like(hits)
    support = np.zeros((len(target), len(p), 33), dtype=np.uint8)
    for j, mark in enumerate(target):
        h, quality = fit.agreement(p, t[j])
        typed = kinds == mark["kind"]
        geometry[j] = h
        hits[j] = h & typed
        full[j] = h & typed & (quality >= 0.9)
        stations = t[j, 0] + (t[j, 1] - t[j, 0]) * ((np.arange(33) + 0.5) / 33)[:, None]
        along = np.einsum("nsd,nd->ns", stations[None] - p[:, :1], axes)
        gap = abs(np.einsum("nsd,nd->ns", stations[None] - p[:, :1], axes[:, ::-1] * [-1, 1]))
        support[j] = (
            (along >= 0)
            & (along <= sizes[:, None])
            & (gap <= 0.5)
            & (abs(axes @ dirs[j]) >= np.cos(np.deg2rad(10)))[:, None]
            & typed[:, None]
        )
    initial = assigned(hits[:, :n])
    initial_full = assigned(full[:, :n])
    base_coverage = support[:, :n].sum(axis=1, dtype=int)
    output = []
    for i, a in enumerate(actions):
        j = n + i
        replaced = a["replaces"]
        keep = list(range(n))
        count = base_coverage
        if replaced:
            keep = [k for k in keep if k not in replaced]
            count = base_coverage - support[:, replaced].sum(axis=1, dtype=int)
        keep.append(j)
        dh = assigned(hits[:, keep]) - initial
        whole = assigned(full[:, keep]) - initial_full
        dif = ((count + support[:, j]) > 0).mean(1) - (base_coverage > 0).mean(1)
        dl = float(lengths @ dif)
        geometric = bool(geometry[:, j].any() or (replaced and geometry[:, replaced].any()))
        output.append((dh, whole, dl, geometric))
    return output


def one(job):
    cv2.setNumThreads(1)
    k, r = job
    if k not in ("ch-fit", "earlier", "fit", "added-fit"):
        raise ValueError("Learning split only")
    actions, x, base, g = bank.load(k, r)
    if not actions:
        return None
    marks = fit.field.labels(k, r)
    labels = outcomes(marks, base, actions, g)
    complete = k.startswith("ch-")
    remaining = [
        j for j, (dh, full, dl, near) in enumerate(labels) if complete or near or abs(dl) > 0.35
    ]
    if not remaining:
        return None
    gain = []
    score = []
    for j in remaining:
        dh, whole, dl, _ = labels[j]
        false = (1 - len(actions[j]["replaces"]) - dh) if complete else 0.0
        gain.append(int(dh > 0 or (dh >= 0 and whole >= 0 and dl >= 1.0)))
        score.append(2.0 * dh + 0.25 * np.clip(dl, -18, 18) + 0.4 * whole - 0.6 * false)
    return r["id"], k, x[remaining], np.asarray(gain), np.asarray(score)


def train():
    extra = bank.extras()
    registered = json.loads((OUT / "additional-fit.json").read_bytes())
    if set(v["id"] for v in registered) != {r["id"] for _, r in extra}:
        raise ValueError("Additional fitting roster changed")
    with ProcessPoolExecutor(7) as pool:
        rows = [
            v for v in pool.map(one, roofs.roster()["fit"] + extra, chunksize=2) if v is not None
        ]
    x = np.vstack([v[2] for v in rows])
    y = np.concatenate([v[3] for v in rows])
    z = np.concatenate([v[4] for v in rows])
    weight = np.concatenate(
        [
            np.full(len(v[3]), (2.3 if v[1] != "ch-fit" else 1.0) / max(1.0, len(v[3]) / 85))
            for v in rows
        ]
    )
    opt = dict(
        max_depth=3,
        max_leaf_nodes=8,
        max_iter=95,
        learning_rate=0.06,
        min_samples_leaf=18,
        l2_regularization=2.3,
        early_stopping=False,
        random_state=7459,
    )
    binary = HistGradientBoostingClassifier(**opt).fit(
        x, y, sample_weight=weight * np.where(y > 0, 2.8, 1.0)
    )
    value = HistGradientBoostingRegressor(**opt).fit(x, z, sample_weight=weight)
    heads = {
        n: fit.trees.export(learner) for n, learner in [("support", binary), ("utility", value)]
    }
    if not np.allclose(
        1 / (1 + np.exp(-fit.trees.endpoint_score(heads["support"], x[:20]))),
        binary.predict_proba(x[:20])[:, 1],
    ) or not np.allclose(fit.trees.endpoint_score(heads["utility"], x[:20]), value.predict(x[:20])):
        raise ValueError("Move checkpoint does not reproduce its fitted estimators")
    destination = OUT / "move-weights.npz"
    np.savez_compressed(
        destination, **{n + "_" + k: a for n, w in heads.items() for k, a in w.items()}
    )
    doc = dict(
        weights=fit.old.sha(destination),
        source=fit.old.sha(Path(__file__)),
        bank=bank.signature(),
        examples=len(x),
        improved=int(y.sum()),
        contributingRoofs=[v[0] for v in rows],
        nativeRoofs=sum(v[1] != "ch-fit" for v in rows),
        additional=fit.old.sha(OUT / "additional-fit.json"),
    )
    roofs.corpus.save(OUT / "move-training.json", doc)
    print(
        "Trained on",
        len(rows),
        "roofs",
        len(x),
        "actual proposed edits",
        int(y.sum()),
        "helpful",
        flush=True,
    )


@lru_cache(maxsize=1)
def weights():
    d = json.loads((OUT / "move-training.json").read_bytes())
    dest = OUT / "move-weights.npz"
    if (
        d["source"] != fit.old.sha(Path(__file__))
        or d["bank"] != bank.signature()
        or d["weights"] != fit.old.sha(dest)
        or d["additional"] != fit.old.sha(OUT / "additional-fit.json")
    ):
        raise ValueError("Move model changed")
    with np.load(dest, allow_pickle=False) as w:
        return {
            n: {k[len(n) + 1 :]: w[k] for k in w.files if k.startswith(n + "_")}
            for n in ("support", "utility")
        }


def predict(x):
    w = weights()
    if not len(x):
        return np.empty(0), np.empty(0)
    return (
        1 / (1 + np.exp(-np.clip(fit.trees.endpoint_score(w["support"], x), -30, 30))),
        fit.trees.endpoint_score(w["utility"], x),
    )


if __name__ == "__main__":
    train()
