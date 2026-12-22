"""Learn the geometric and optical evidence for continuous survey-supported spans."""

import os
import sys
from functools import lru_cache

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_line_field as model
from . import bench_roof_line_field as bench
from . import drainage_roof_samples as aerial
from .roof_line_field_data import OUT, WORK
from .score_stepped_roofs import shell
from .small_eave_returns import digest, read, write
from .train_stepped_roof import table


@lru_cache(maxsize=2)
def answers(group):
    return read(aerial.WORK / group / "answers.json")


def targets(xy, ref):
    ref = np.asarray(ref).reshape(-1, 2, 2)
    if not len(ref) or not len(xy):
        return np.zeros(len(xy), bool)

    def delta(z):
        return z[:, 1] - z[:, 0]

    lq = np.linalg.norm(delta(xy), axis=1)
    lr = np.linalg.norm(delta(ref), axis=1)
    unitq = delta(xy) / lq[:, None]
    unitr = delta(ref) / lr[:, None]
    similar = np.abs(unitq @ unitr.T) >= np.cos(np.deg2rad(10))
    ratio = lq[:, None] / lr[None, :]

    def directed(a, b, length):
        d = a[:, None] - b[None, :, :1]
        u = delta(b) / length[:, None]
        t = np.clip((d * u[None, :, None]).sum(-1), 0, length[None, :, None])
        return np.linalg.norm(d - t[:, :, :, None] * u[None, :, None], axis=-1).max(-1)

    gap = np.where(ratio <= 1, directed(xy, ref, lr), directed(ref, xy, lq).T)
    return np.any(similar & (gap <= 0.45) & (ratio >= 0.55) & (ratio <= 1 / 0.55), axis=1)


def cache(job):
    group, row = job
    cv2.setNumThreads(1)
    folder = aerial.WORK / group
    path = WORK / "ranker-data" / (row["id"] + ".npz")
    im, _ = aerial.photographs(folder, row)
    bound = read(folder / "graphs" / (row["id"] + ".json"))
    prior = [
        dict(kind=line["kind"], points=(np.asarray(line["points"]) * 2).tolist())
        for line in bound["graph"]["lines"]
    ]
    xy, x = model.observation(bench.trial_session(), im, shell(bound), row["g"], prior)
    ref = bench.truth(row, answers(group)[row["id"]])
    y = np.stack([targets(xy * row["g"], ref[k]) for k in model.KINDS], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, x=x, y=y)
    return path


def fit():
    tasks = bench.jobs(["fit", "rankfit"])
    assert len({r["id"] for _, r in tasks}) == len(tasks)
    print("Gathering line evidence", len(tasks), flush=True)
    paths = bench.parallel(cache, tasks)
    blocks, ys, weights = [], [], []
    for file in paths:
        with np.load(file) as data:
            x, y = data["x"], data["y"]
        if len(x):
            blocks.append(x)
            ys.append(y)
            weights.extend([1 / np.sqrt(max(12, len(y)))] * len(y))
    x, y, w = np.concatenate(blocks), np.concatenate(ys), np.asarray(weights)
    packed = {}
    for i, k in enumerate(model.KINDS):
        yi = y[:, i]
        sample = w.copy()
        for role in (True, False):
            sample[yi == role] *= len(yi) / (2 * sample[yi == role].sum())
        estimator = HistGradientBoostingClassifier(
            random_state=2351,
            max_iter=160,
            max_depth=5,
            max_leaf_nodes=22,
            min_samples_leaf=28,
            learning_rate=0.075,
            l2_regularization=4,
            early_stopping=False,
        )
        estimator.fit(x, yi, sample_weight=sample)
        packed.update({k + "_" + n: v for n, v in table(estimator, x, 5).items()})
    file = WORK / "selector.npz"
    np.savez_compressed(file, **packed)
    write(
        OUT / "selector-training.json",
        dict(
            roofs=len(tasks),
            examples=len(x),
            positives=dict(zip(model.KINDS, y.sum(0).tolist(), strict=True)),
            weights=digest(file),
            field=digest(WORK / "field.onnx"),
            trainingInputs={s: digest(aerial.WORK / s / "inputs.json") for s in ("fit", "rankfit")},
        ),
    )
    print("Fitted", len(x), y.sum(0), flush=True)


if __name__ == "__main__":
    fit()
    if sys.platform == "darwin":
        os._exit(0)
