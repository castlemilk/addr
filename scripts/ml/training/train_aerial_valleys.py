"""Fit and validate aerial valley scores on separate geographic roof sets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import cv2
import numpy as np

from .. import aerial_valley_evidence as evidence
from ..scene_training import atomic_json
from . import aerial_valley_inputs as data
from . import aerial_valley_roofs as panel
from . import edit_valley_weights as old
from .prepare_parallel_folds import compressed, saved

digest = panel.source.digest
FIT = panel.OUT / "fit.json"
CALIBRATION = panel.OUT / "calibration.json"


@cache
def features_dir():
    return data.WORK / ("features-" + digest(evidence.__file__)[:12])


def filename(split, job):
    return features_dir() / split / ("-".join(job) + ".json.gz")


def record(uid, city, photo, roof, g, refs, classify):
    base = data.baseline(uid, city, photo, roof, g)
    rows, x = evidence.pool(photo, roof, g, base)
    points = np.asarray([r.points / g for r in rows]).reshape(-1, 2, 2)
    if len(points):
        matches = old.proximity(points, refs["valley"], g)
        if classify is None:
            lab = matches.astype(int)
        else:
            types = classify(points)
            lab = np.where(matches, 1, np.where(types < 0, -1, types == 3)).astype(int)
    else:
        lab = np.empty(0, int)

    # Only the evaluator uses surveyed folds. The model receives RGB and the outline.
    def aslist(v):
        return np.asarray(v).round(5).tolist()

    return dict(
        id=uid,
        city=city,
        input=data.input_hash(photo, roof, g),
        g=g,
        base=base,
        refs={k: aslist(refs[k]) for k in ("ridge", "hip", "valley")},
        complete=classify is None,
        kinds=[r.kind for r in rows],
        groups=[r.group for r in rows],
        p=aslist(points),
        x=aslist(x),
        y=lab.tolist(),
    )


def collect(task):
    split, job = task
    path = filename(split, job)
    if path.is_file():
        return
    cv2.setNumThreads(1)
    city = data.region(job)
    records = [
        record(uid, city, photo, roof, g, refs, judge)
        for uid, photo, roof, g, refs, judge in old.cases(job)
        if data.selected(split, city, uid)
    ]
    compressed(path, records)


def read_rows(split):
    return [r for job in sorted(old.jobs(split)) for r in saved(filename(split, job))]


def compact(learner):
    trees = []
    for step in learner._predictors:
        n = step[0].nodes
        trees.append(
            dict(
                feature=n["feature_idx"].tolist(),
                at=n["num_threshold"].tolist(),
                left=n["left"].tolist(),
                right=n["right"].tolist(),
                value=n["value"].tolist(),
                leaf=n["is_leaf"].tolist(),
            )
        )
    return dict(bias=float(learner._baseline_prediction[0, 0]), trees=trees)


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .. import roof_aerial_valleys as model

    dev = read_rows("train")
    validation = read_rows("validation")

    def ids(rows):
        return {(r["city"], r["id"]) for r in rows}

    if ids(dev) & ids(validation):
        raise ValueError("Training and validation roofs overlap")
    if {r["id"] for r in dev + validation} & panel.roster()[1].keys():
        raise ValueError("A confirmation roof was used for fitting")
    xx = []
    yy = []
    ww = []
    for r in dev:
        y = np.array(r["y"])
        if not len(y):
            continue
        x = np.array(r["x"], np.float32)
        known = y >= 0
        # Similar candidate bearings compete for one physical outlet. Balance
        # the repeated hypotheses so a complicated footprint cannot dominate.
        groups = np.array(r["groups"])
        _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
        weight = np.maximum(0.22, 1 / np.sqrt(counts[inverse]))
        xx.extend(x[known])
        yy.extend(y[known])
        ww.extend(weight[known])
    x = np.array(xx)
    y = np.array(yy)
    learner = HistGradientBoostingClassifier(
        max_iter=150,
        max_leaf_nodes=13,
        min_samples_leaf=22,
        learning_rate=0.075,
        l2_regularization=3,
        random_state=43,
        early_stopping=False,
    )
    learner.fit(x, y, sample_weight=np.array(ww) * np.where(y, 3.0, 1.0))
    weights = compact(learner)
    weights.update(features=list(evidence.NAMES), extractor=digest(evidence.__file__))
    portable = model.predict_scores(x[:512], weights)
    if not np.allclose(portable, learner.predict_proba(x[:512])[:, 1], atol=1e-10):
        raise ValueError("Exported weights differ from the fitted estimator")
    data.WORK.mkdir(exist_ok=True, parents=True)
    atomic_json(data.WORK / "weights.json", weights)
    atomic_json(
        data.WORK / "fit.json",
        dict(
            trainIds=sorted(ids(dev)),
            validationIds=sorted(ids(validation)),
            trainingAreas=sorted(old.jobs("train")),
            calibrationAreas=sorted(old.jobs("validation")),
            positives=int(y.sum()),
            negatives=int((y == 0).sum()),
            features=digest(evidence.__file__),
            weights=digest(data.WORK / "weights.json"),
        ),
    )
    print("fit", len(dev), len(validation), len(y), int(y.sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("collect", "fit"))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.stage == "collect":
        tasks = [(s, j) for s in ("train", "validation") for j in sorted(old.jobs(s))]
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(collect, tasks))
    else:
        fit()
