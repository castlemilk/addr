"""Separate attachment support from patch quality. Fit only the older development split."""

from pathlib import Path

import numpy as np
from shapely import Polygon, from_wkt
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingClassifier

from ..roof_return_fit import tree_predict
from . import collect_contact_profiles as source
from .reserve_contact_check import OUT, digest, prev, write
from .train_lower_returns import numeric


def train_data(g):
    if g != "fit":
        raise ValueError("Fitting split only")
    xx = []
    yy = []
    mass = []
    stats = dict(tiles=[], roofs=set(), intact=0, removed=0)
    for job in source.jobs(g):
        _, t, s, *_ = job
        stats["tiles"].append(t)
        bank = source.collected(job)
        x, ij = source.load(job)
        rows = prev.inputs(t, s)[0]
        labels = prev.labels(t, s)
        if not len(x):
            continue
        xx.append(x)
        y = np.zeros((len(ij), 2))
        weights = np.ones(len(ij))
        for i, (row, label, a) in enumerate(zip(rows, labels, bank, strict=True)):
            if not row["uid"] == label["uid"] == a["uid"]:
                raise ValueError("Different subject")
            stats["roofs"].add(row["uid"])
            k = np.flatnonzero(ij[:, 0] == i)
            weights[k] = 1.0 / np.sqrt(max(1, len(k)))
            if label["kind"] == "intact":
                stats["intact"] += 1
                continue
            stats["removed"] += 1
            target = from_wkt(label["reference"]).difference(from_wkt(row["p"]))
            for j in k:
                q = Polygon(a["bank"][ij[j, 1]]["ring"])
                hit = q.intersection(target).area
                y[j] = [hit / q.area, hit / target.area]
        yy.append(y)
        mass.append(weights)
    stats["roofs"] = sorted(stats["roofs"])
    return np.vstack(xx), np.vstack(yy), np.concatenate(mass), stats


def predict(x, w):
    if not len(x):
        return np.empty((0, 2))
    attachment, quality = [
        {k[len(name) :]: v for k, v in w.items() if k.startswith(name)}
        for name in ("join_", "fit_")
    ]
    logit = w["bias"] + w["scale"] * tree_predict(x, attachment)
    return np.column_stack([1 / (1 + np.exp(-np.clip(logit, -35, 35))), tree_predict(x, quality)])


def train():
    x, y, mass, stats = train_data("fit")
    precision, recall = y.T
    quality = np.minimum(precision, recall)
    # Keep raised but separate roofs as hard negatives. A small correct fragment
    # contributes evidence of contact even when it is not a usable drawing.
    positive = (precision >= 0.65) & (recall >= 0.25)
    good = quality >= 0.65
    print(x.shape, stats["intact"], stats["removed"], positive.sum(), good.sum(), flush=True)
    join = GradientBoostingClassifier(
        n_estimators=120,
        learning_rate=0.057,
        max_depth=3,
        max_features=0.42,
        min_samples_leaf=12,
        subsample=0.86,
        random_state=71,
    )
    join.fit(x, positive, sample_weight=mass * np.where(positive, 6.0, 1.0))
    fit = ExtraTreesRegressor(
        n_estimators=112,
        max_depth=16,
        min_samples_leaf=4,
        max_features=0.35,
        n_jobs=3,
        random_state=513,
    )
    fit.fit(x, 0.55 * quality + 0.45 * good, sample_weight=mass * np.where(good, 4.0, 1.0))
    from types import SimpleNamespace

    estimators = join.estimators_.ravel()
    bias = np.log(join.init_.class_prior_[1] / join.init_.class_prior_[0])
    w = dict(bias=bias, scale=join.learning_rate * len(estimators))
    for key, model in [("join_", SimpleNamespace(estimators_=estimators)), ("fit_", fit)]:
        w.update({key + k: v for k, v in numeric(model).items()})
    test = x[::13]
    np.testing.assert_allclose(
        predict(test, w),
        np.column_stack([join.predict_proba(test)[:, 1], fit.predict(test)]),
        atol=1e-6,
    )
    np.savez_compressed(OUT / "contact.npz", **w)
    write(
        OUT / "fit.json",
        dict(
            **stats,
            features=x.shape[1],
            samples=len(x),
            attached=int(positive.sum()),
            matches=int(good.sum()),
            weights=digest(OUT / "contact.npz"),
            code=digest(Path(__file__)),
            featuresCode=digest(Path(source.contact.__file__)),
        ),
    )
    print("Verified numeric export", len(test))


if __name__ == "__main__":
    train()
