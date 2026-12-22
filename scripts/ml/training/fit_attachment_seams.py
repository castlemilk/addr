"""Learn how much of a lower section belongs inside the footprint using the fit split alone."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingClassifier

from ..roof_return_fit import tree_predict
from . import collect_attachment_seams as feat
from .reserve_contact_check import digest, write
from .reserve_roof_seams import OUT, jobs, profiles
from .train_contact_profiles import train_data
from .train_lower_returns import numeric


def infer(x, params):
    if len(x) == 0:
        return np.zeros((0, 2))

    def model(prefix):
        return {k[len(prefix) :]: v for k, v in params.items() if k.startswith(prefix)}

    support = tree_predict(x, model("area_"))
    logit = params["bias"] + params["scale"] * tree_predict(x, model("boost_"))
    return np.column_stack((support, 1 / (1 + np.exp(-np.clip(logit, -36, 36)))))


def versions():
    return [
        digest(Path(f)) for f in (__file__, feat.__file__, feat.measure.__file__, profiles.__file__)
    ]


def train():
    if (OUT / "locked.json").exists():
        raise ValueError("Use a new directory for a different run")
    old, y, mass, split = train_data("fit")
    xx = []
    ids = []
    start = 0
    for job in jobs("fit"):
        raw = profiles.load(job)[0]
        x, k = feat.load(job)
        if len(k):
            np.testing.assert_allclose(x[:, : raw.shape[1]], raw[k], atol=0.00011)
            xx.append(x)
            ids.append(k + start)
        start += len(raw)
    assert start == len(old)
    i = np.concatenate(ids)
    x = np.vstack(xx)
    prec, rec = y[i].T
    support = np.minimum(prec, rec)
    hit = support >= 0.65
    useful = (prec >= 0.70) & (rec >= 0.48)
    # Weight the same physical roof less when many almost identical fits compete.
    # The first forest scores the usable fraction, the second challenges an
    # attachment against raised objects that also have a measured edge.
    weight = mass[i]
    hard = (
        (x[:, 2] >= 0.50)
        & (x[:, 17] >= 0.46)
        & (x[:, 47] >= 0.52)
        & (x[:, 60] < 0.14)
        & (x[:, 66] > 1.28)
    )
    focus = hard | (support > 0.1)
    print(len(x), sum(hit), sum(focus), sum(useful), flush=True)
    area = ExtraTreesRegressor(
        n_estimators=128,
        min_samples_leaf=3,
        max_depth=17,
        max_features=0.32,
        n_jobs=3,
        random_state=625,
    )
    area.fit(
        x, 0.42 * hit + 0.34 * support + 0.24 * prec, sample_weight=weight * np.where(hit, 3.0, 1.0)
    )
    boost = GradientBoostingClassifier(
        n_estimators=106,
        learning_rate=0.063,
        max_depth=3,
        min_samples_leaf=9,
        max_features=0.34,
        subsample=0.88,
        random_state=618,
    )
    boost.fit(
        x[focus], useful[focus], sample_weight=weight[focus] * np.where(useful[focus], 4.0, 1.0)
    )
    trees = boost.estimators_.ravel()
    params = dict(
        scale=boost.learning_rate * len(trees),
        bias=np.log(boost.init_.class_prior_[1] / boost.init_.class_prior_[0]),
    )
    for name, m in [("area_", area), ("boost_", SimpleNamespace(estimators_=trees))]:
        params.update({name + k: v for k, v in numeric(m).items()})
    hold = x[::13]
    expected = np.column_stack((area.predict(hold), boost.predict_proba(hold)[:, 1]))
    np.testing.assert_allclose(infer(hold, params), expected, atol=1e-6)
    np.savez_compressed(OUT / "seam.npz", **params)
    write(
        OUT / "fit.json",
        dict(
            **split,
            weights=digest(OUT / "seam.npz"),
            version=versions(),
            features=x.shape[1],
            samples=len(x),
            matches=int(hit.sum()),
            hardExamples=int(focus.sum()),
            partial=int(useful.sum()),
        ),
    )


if __name__ == "__main__":
    train()
