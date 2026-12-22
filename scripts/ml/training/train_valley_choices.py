"""Fit photo and neighbourhood weights on the separate survey development roster."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_valley_choices as model
from . import valley_outlet_sources as src
from .edit_crest_weights import write_atomic_npz
from .train_interior_valleys import export
from .validate_valley_geographies import digest, read, write

WORK = Path(".run/valley-choices")
OUT = Path("docs/mooroolbark-residential/valley-choices")


def build(row):
    p, x = row
    return model.context(p, x)


def arrays(split):
    bank = src.WORK / (split + ".npz")
    with np.load(bank) as a:
        ids, p, x, y = [a[k] for k in ("ids", "p", "x", "y")]
    starts = np.flatnonzero(np.diff(ids, prepend=-1))
    ends = np.r_[starts[1:], len(ids)]
    with ProcessPoolExecutor(4) as pool:
        features = np.concatenate(
            list(
                pool.map(
                    build,
                    [(p[i:j], x[i:j]) for i, j in zip(starts, ends, strict=True)],
                    chunksize=8,
                )
            )
        )
    print(split, features.shape, len(starts), y.sum(0), flush=True)
    np.save(WORK / (split + "-context.npy"), features)
    return features, y, ids


def contests(split):
    """Each positive is compared only with overlapping competitors on its own roof."""
    with np.load(src.WORK / (split + ".npz")) as bank:
        ids, p, x, y = [bank[k] for k in ("ids", "p", "x", "y")]
    starts = np.flatnonzero(np.diff(ids, prepend=-1))
    ends = np.r_[starts[1:], len(ids)]
    grade = y[:, 0].astype(int) + y[:, 2]
    features = model.end_features(x)
    duels = []
    roofs = []
    for i, j in zip(starts, ends, strict=True):
        for h in np.flatnonzero(grade[i:j]) + i:
            match = model.base.pairs.folds.same_branch(p[h], p[i:j], tolerance=0.31)
            weaker = np.flatnonzero(match & (grade[i:j] < grade[h])) + i
            if not len(weaker):
                continue
            duels.append(features[h] - features[weaker])
            roofs.extend([int(ids[i])] * len(weaker))
    return np.vstack(duels), np.array(roofs)


def rank_ends():
    from sklearn.linear_model import LogisticRegression

    a, ids = contests("train")
    b, bids = contests("calibration")
    weight = 1 / np.sqrt(np.bincount(ids)[ids])
    x = np.concatenate([a, -a])
    y = np.arange(len(x)) < len(a)
    fit = LogisticRegression(fit_intercept=False, C=0.65, max_iter=500, tol=1e-8).fit(
        x, y, sample_weight=np.tile(weight, 2)
    )
    w = fit.coef_[0]
    report = dict(
        pairs=len(a),
        roofs=len(set(ids)),
        calibrationPairs=len(b),
        calibrationRoofs=len(set(bids)),
        wins=int(np.sum(b @ w > 0)),
        weights=w.tolist(),
        trainSha=digest(src.WORK / "train.npz"),
        calibrationSha=digest(src.WORK / "calibration.npz"),
    )
    write(OUT / "endpoints.json", report)
    print(report, flush=True)


def fit():
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    meta = read(src.OUT / "development.json")
    groups = src.rosters()
    for key, part in groups.items():
        if (
            len(part) != meta[key]["roster"]
            or digest(src.OUT / (key + "-annotations.jsonl.gz")) != meta[key]["sha256"]
        ):
            raise ValueError("Development cohort changed")
    x, y, ids = arrays("train")
    cx, cy, cids = arrays("calibration")
    hit, wrong, precise = y.T
    # Avoid letting many nearly identical variants of a single long line dominate.
    repeat = np.sqrt(1 + x[:, 107])
    if not np.isfinite(repeat).all():
        raise ValueError("Invalid neighbourhood support")
    w = np.select([precise, hit, wrong], [3.2, 2.6, 1.55], default=1.0) / (
        repeat**0.55 * np.maximum(1, (np.bincount(ids)[ids] / 100) ** 0.4)
    )
    learner = HistGradientBoostingClassifier(
        max_iter=175,
        max_leaf_nodes=21,
        max_depth=7,
        min_samples_leaf=22,
        learning_rate=0.093,
        l2_regularization=1.6,
        random_state=421,
        early_stopping=False,
    )
    learner.fit(x, hit, sample_weight=w)
    head = export(learner)
    write_atomic_npz(WORK / "head.npz", head)
    np.testing.assert_allclose(
        model.base.logits(cx[:500], head), learner.decision_function(cx[:500]), atol=1e-6
    )
    p = learner.predict_proba(cx)[:, 1]
    np.save(WORK / "cal-scores.npy", p)
    rates = []
    for t in (0.2, 0.35, 0.5, 0.6, 0.7, 0.8, 0.9):
        take = p >= t
        rates.append(
            dict(
                at=t,
                total=int(take.sum()),
                positive=int(cy[take, 0].sum()),
                roofs=len(set(cids[take])),
            )
        )
    report = dict(
        development=meta,
        validation=rates,
        sha256=digest(WORK / "head.npz"),
        features=x.shape[1],
        trainingBank=digest(src.WORK / "train.npz"),
    )
    write(OUT / "training.json", report)
    print(rates, flush=True)
    rank_ends()


if __name__ == "__main__":
    fit()
