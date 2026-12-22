"""Learn attachment at the scale of an individual wing as well as the whole omission."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingClassifier

from ..roof_return_fit import tree_predict
from . import prepare_cover_roles as data
from .reserve_contact_check import digest, read, write
from .reserve_cover_roofs import OUT, jobs
from .train_contact_profiles import train_data
from .train_lower_returns import numeric


def versions():
    return [digest(Path(__file__)), *data.versions()]


def forest(x, w, name):
    return tree_predict(x, {k[len(name) :]: v for k, v in w.items() if k.startswith(name)})


def infer(x, w):
    if len(x) == 0:
        return np.empty((0, 3))

    def logit(prefix):
        z = float(w[prefix + "bias"]) + float(w[prefix + "scale"]) * forest(x, w, prefix + "tree_")
        return 1 / (1 + np.exp(-z.clip(-40, 40)))

    return np.column_stack([logit("normal_"), logit("wing_"), forest(x, w, "area_")])


def train():
    if (OUT / "locked.json").exists():
        raise ValueError("Keep the archived test intact")
    raw, y, mass, split = train_data("fit")
    x = np.vstack([v for j in jobs("fit") if len(v := data.load(j)[0])])
    np.testing.assert_equal(x[:, : raw.shape[1]], raw)
    prec, rec = y.T
    # A second attached surface may account for a minority of the missing area.
    # Reward high purity there. Small slivers are kept out of the positives.
    good = np.minimum(prec, rec) >= 0.65
    component = (prec >= 0.80) & (rec >= 0.20) & (x[:, 76] * prec >= 8)
    usable = good | component
    focus = (x[:, 60] < 0.3) & (x[:, 65] < 0.45) & (x[:, 66] >= 0.95) & (x[:, 2] >= 0.32)
    keep = focus | usable | (prec > 0.10)
    print("candidate rows", x.shape, sum(good), sum(usable), sum(keep), flush=True)
    weights = {}
    reference = []
    sample = x[::31]
    for name, labels, features in [("normal_", good, raw), ("wing_", usable, x)]:
        clf = GradientBoostingClassifier(
            n_estimators=98,
            learning_rate=0.073,
            subsample=0.82,
            max_depth=3,
            min_samples_leaf=10,
            max_features=0.29,
            random_state=497,
        )
        clf.fit(
            features[keep],
            labels[keep],
            sample_weight=mass[keep] * np.where(labels[keep], 5.5, 1.0),
        )
        trees = clf.estimators_.ravel()
        weights.update(
            {name + "tree_" + k: v for k, v in numeric(SimpleNamespace(estimators_=trees)).items()}
        )
        weights[name + "bias"] = np.log(clf.init_.class_prior_[1] / clf.init_.class_prior_[0])
        weights[name + "scale"] = clf.learning_rate * len(trees)
        reference.append(clf.predict_proba(features[::31])[:, 1])
    score = 0.58 * prec + 0.22 * np.minimum(prec, rec) + 0.20 * usable
    reg = ExtraTreesRegressor(
        n_estimators=96,
        min_samples_leaf=3,
        max_depth=18,
        max_features=0.28,
        random_state=413,
        n_jobs=3,
    )
    reg.fit(x, score, sample_weight=mass * np.where(usable, 3.5, 1.0))
    weights.update({"area_" + k: v for k, v in numeric(reg).items()})
    reference.append(reg.predict(sample))
    np.testing.assert_allclose(infer(sample, weights), np.stack(reference, axis=1), atol=1e-6)
    np.savez_compressed(OUT / "parts.npz", **weights)
    write(
        OUT / "fit.json",
        dict(
            **split,
            version=versions(),
            weights=digest(OUT / "parts.npz"),
            features=x.shape[1],
            rows=len(x),
            whole=int(good.sum()),
            parts=int(usable.sum()),
        ),
    )


def weights():
    stamp = read(OUT / "fit.json")
    if stamp["version"] != versions() or stamp["weights"] != digest(OUT / "parts.npz"):
        raise ValueError("Changed cover model")
    with np.load(OUT / "parts.npz") as z:
        return dict(z)


if __name__ == "__main__":
    train()
