"""Fit the crest axis and complete extent on native training photographs only."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .. import natural_crest as geom
from .. import natural_crest_model as model
from . import natural_crest_roofs as roofs
from . import train_vicmap_long_folds as trees

OUT, WORK, old = roofs.OUT, roofs.WORK, roofs.old


def references(split):
    if split not in ("train", "dev"):
        raise ValueError("Only training and development references are available to fitting")
    ids = {r["id"]: r["chip"] for r in old.read(OUT / "enrollment.json")[split]}
    marks = {}
    for source in ("train", "calibration"):
        for r in old.corpus.records(roofs.cases.corpus.SURVEY / (source + ".jsonl")):
            if r["id"] in ids:
                if r["image"]["sha256"] != ids[r["id"]]:
                    raise ValueError("Reference photograph differs")
                marks[r["id"]] = [
                    m for m in r["internalLines"] if m["kind"] == "ridge" and len(m["points"]) == 2
                ]
    if set(marks) != set(ids):
        raise ValueError("Missing registered reference")
    return marks


def targets(p, marks, g):
    """Score a physical axis and its two finite ends independently in survey metres."""
    physical = np.zeros(len(p))
    quality = np.zeros(len(p))
    length, u = geom.base.axes(p)
    for m in marks:
        ref = geom.base.path(m) * g
        d = ref[1] - ref[0]
        size = np.linalg.norm(d)
        if size < 0.1:
            continue
        direction = d / size
        local = np.stack(((p - ref[0]) @ direction, (p - ref[0]) @ geom.normal(direction)), axis=2)
        inv = np.stack(
            (
                np.einsum("nkd,nd->nk", ref[None] - p[:, :1], u),
                np.einsum("nkd,nd->nk", ref[None] - p[:, :1], geom.normal(u)),
            ),
            axis=2,
        )
        prec = old.fit.inside_fraction(local[:, 0], local[:, 1], 0.50, np.full(len(p), size))
        recall = old.fit.inside_fraction(inv[:, 0], inv[:, 1], 0.50, length)
        cos = abs(u @ direction)
        # A fragment can be on the right crest even when the model still has to extend it.
        support = (prec > 0.76) & (cos > 0.979) & (recall > 0.12)
        physical = np.maximum(physical, support)
        tips = np.linalg.norm(
            p - np.where(((u @ direction) >= 0)[:, None, None], ref[None], ref[None, ::-1]), axis=2
        )
        angular = np.clip((cos - 0.93) / 0.07, 0, 1)
        f1 = 2 * prec * recall / np.maximum(0.0001, prec + recall)
        end = np.exp(-tips / 0.85).mean(1)
        q = angular * (
            0.63 * f1 + 0.20 * np.minimum(prec, recall) + 0.17 * end * np.sqrt(prec * recall)
        )
        quality = np.maximum(quality, q)
    return physical.astype(bool), quality


def samples(job):
    row, base, marks = job
    cv2.setNumThreads(1)
    im, roof, g = old.fit.field.photo_roof(roofs.ROLE, row)
    frame = geom.Frame(im, roof, g)
    rng = np.random.default_rng(int(hashlib.sha256(row["id"].encode()).hexdigest()[:12], 16))
    xs = []
    ys = []
    qs = []
    ws = []
    considered = 0
    slots = 0
    for i, line in enumerate(base["lines"]):
        if line["kind"] != "ridge":
            continue
        item = frame.propose(base["lines"], i)
        if item is None:
            continue
        p, c, x = item
        axis, q = targets(p, marks, g)
        n = len(p)
        considered += n
        slots += 1
        # Keep the incumbent, rollback, representative alternatives and high-quality near misses.
        pick = np.unique(
            np.r_[
                0,
                np.flatnonzero(c[:, 1] == geom.End.EARLIER),
                np.argsort(q, kind="stable")[-min(10, n) :],
                rng.choice(n, min(70, n), replace=False),
            ]
        )
        xs.append(model.features(x)[pick])
        ys.append(axis[pick])
        qs.append(q[pick])
        ws.append(np.full(len(pick), 1 / len(pick)))
    if not xs:
        return None
    return (
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(qs),
        np.concatenate(ws) / np.sqrt(slots),
        considered,
        slots,
    )


def fit():
    rows = roofs.photos("train")
    marks = references("train")
    base = {r["id"]: r for r in old.corpus.records(WORK / "train-baseline.jsonl")}
    jobs = [(r, base[r["id"]], marks[r["id"]]) for r in rows]
    with ProcessPoolExecutor(6) as pool:
        entries = [x for x in pool.map(samples, jobs, chunksize=3) if x is not None]
    X, y, q, w = [np.concatenate([s[k] for s in entries]) for k in range(4)]
    w = w / w.mean()
    split = dict(
        trainingRoofs=len(rows),
        roofsWithRidgeSeeds=len(entries),
        ridgeSeeds=sum(s[5] for s in entries),
        pathsConsidered=sum(s[4] for s in entries),
        retainedPaths=len(X),
        positiveAxis=int(y.sum()),
        featureColumns=X.shape[1],
    )
    print("Fitting native samples", split, flush=True)
    params = dict(
        max_iter=150,
        max_depth=5,
        max_leaf_nodes=24,
        min_samples_leaf=26,
        learning_rate=0.085,
        l2_regularization=2.5,
        early_stopping=False,
        random_state=4307,
    )
    weights = {}
    for name, learner, t in (
        ("axis", HistGradientBoostingClassifier(**params), y),
        ("extent", HistGradientBoostingRegressor(**params), q),
    ):
        learner.fit(X, t, sample_weight=w)
        exported = trees.export(learner)
        probe = X[:: max(1, len(X) // 1000)]
        pred = learner.decision_function(probe) if name == "axis" else learner.predict(probe)
        if not np.allclose(trees.endpoint_score(exported, probe), pred, atol=1e-8):
            raise ValueError("Export differs from training model")
        path = OUT / (name + ".npz")
        np.savez_compressed(path, **exported)
        weights[name] = model.sha(path)
    old.corpus.save(
        OUT / "training.json",
        dict(
            parent=roofs.PARENT.name,
            geometry=model.sha(Path(geom.__file__)),
            trainer=model.sha(Path(__file__)),
            registration=model.sha(OUT / "enrollment.json"),
            trainingDrawings=model.sha(WORK / "train-baseline.jsonl"),
            weights=weights,
            samples=split,
            learner=params,
            images="original native RGB; no synthetic image changes or endpoint fragments",
        ),
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    fit()
