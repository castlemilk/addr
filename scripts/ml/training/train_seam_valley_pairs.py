"""Fit competing valley placements on the training roofs, before calibration or confirmation."""

from functools import cache

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import seam_valley_pairs as pairs
from .. import valley_branches
from ..scene_training import atomic_json
from . import train_seam_valleys as train
from .train_valley_branches import export

WEIGHTS = train.panel.WORK / "fitted-pairs.npz"
FIT = train.panel.WORK / "pair-fit.json"


@cache
def primary_weights():
    with np.load(train.WEIGHTS, allow_pickle=False) as w:
        return {k: w[k] for k in w.files if k != "features"}


def examples(row, pool, labels):
    truth = np.array(row["refs"])
    g = row["g"]
    if not len(pool.points):
        return [], []
    hits = (
        np.array([train.matching(pool.points, [p], g) for p in truth], bool)
        .reshape(len(truth), len(pool.points))
        .T
    )
    scores = valley_branches.probabilities(pool.features, primary_weights())
    x, y = [], []
    for j, kind in enumerate(pool.kinds):
        if kind != "existing":
            continue
        indices = pairs.nearby(pool, j, g)
        selected = []
        better = []
        for i in indices:
            if i == j or pool.kinds[i] in ("crest", "existing"):
                continue
            old_present = hits[j].any()
            new_present = hits[i].any()
            # On partial flights a shift away from an independently height-confirmed
            # valley needs positive evidence for the successor, even on a roof with no marks.
            if labels[j] == 1 and labels[i] != 1:
                target = False
            elif labels[i] == 1 and labels[j] == 0:
                target = True
            elif new_present and not old_present:
                target = True
            elif old_present and not new_present:
                target = False
            elif old_present and new_present and (hits[i] & hits[j]).any():
                # Prefer a full span with correctly placed ends, accounting for endpoint reversal.
                common = truth[hits[i] & hits[j]]

                def gap(index, common=common):
                    p = pool.points[index]
                    return min(
                        float(np.linalg.norm(r - v, axis=1).mean() * g)
                        for r in common
                        for v in (p, p[::-1])
                    )

                difference = gap(j) - gap(i)
                if abs(difference) < 0.18:
                    continue
                target = difference > 0
            elif labels[i] == 0 and labels[j] >= 0:
                target = False
            else:
                continue
            selected.append(i)
            better.append(target)
        if selected:
            x.append(pairs.features(pool, scores, j, np.array(selected), g))
            y.extend(better)
    return x, y


def fit():
    parts = []
    y = []
    for job in sorted(train.cases.fit.old.jobs("train")):
        for row, pool, labels in train.records("train", job):
            x, ys = examples(row, pool, labels)
            parts.extend(x)
            y.extend(ys)
    if len(y) < 100 or sum(y) < 30:
        raise ValueError("Insufficient surveyed competing placements")
    x, ys = np.concatenate(parts), np.array(y)
    est = HistGradientBoostingClassifier(
        max_iter=90,
        max_leaf_nodes=9,
        min_samples_leaf=28,
        early_stopping=False,
        l2_regularization=3,
        learning_rate=0.06,
        random_state=301,
    )
    est.fit(x, ys, sample_weight=np.where(ys, min(8, max(1, (~ys).sum() / ys.sum() * 0.5)), 1))
    weights = export(est)
    actual = valley_branches.probabilities(x[:100], weights)
    if not np.allclose(actual, est.predict_proba(x[:100])[:, 1], atol=1e-6):
        raise ValueError("Exported pair model differs")
    np.savez_compressed(WEIGHTS, **weights, features=np.array(pairs.NAMES))
    atomic_json(
        FIT,
        dict(
            training=train.cases.digest(train.FIT),
            primary=train.cases.digest(train.WEIGHTS),
            pairs=len(y),
            better=sum(map(int, y)),
            features=train.cases.digest(pairs.__file__),
            weights=train.cases.digest(WEIGHTS),
        ),
    )
    print(len(y), sum(y), "survey-labelled alternatives", flush=True)


if __name__ == "__main__":
    fit()
