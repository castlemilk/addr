"""Fit a four-way crease model using only the development surveys."""

from copy import copy

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix

from .. import roof_valley_layouts as model
from . import train_valley_choices as old
from .edit_crest_weights import write_atomic_npz
from .terrace_rim_learning import reference_pairs
from .train_interior_valleys import export
from .train_wing_valley_spans import survey_lines
from .validate_valley_geographies import digest, read, write
from .valley_layout_sources import OUT, WORK


def dataset(split, rows):
    bank = old.src.WORK / (split + ".npz")
    with np.load(bank) as a:
        ids, p, x, y = [a[k] for k in ("ids", "p", "x", "y")]
    path = old.WORK / (split + "-context.npy")
    features = np.load(path) if path.exists() else old.arrays(split)[0]
    np.testing.assert_allclose(features[:, : x.shape[1]], x, atol=1e-5)
    starts = np.flatnonzero(np.diff(ids, prepend=-1))
    labels = np.zeros((len(x), 3), dtype=bool)
    for i, j in zip(starts, np.r_[starts[1:], len(ids)], strict=True):
        row = rows[ids[i]]
        for k, kind in enumerate(model.ROLES[1:]):
            labels[i:j, k] = reference_pairs(p[i:j], survey_lines(row, kind)).any(1)
    np.testing.assert_array_equal(labels[:, 0], y[:, 0])
    unique = labels.sum(1) <= 1
    target = np.where(labels.any(1), 1 + labels.argmax(1), 0)
    details = dict(
        roofs=len(starts),
        samples=np.bincount(target[unique], minlength=4).tolist(),
        ambiguous=int((~unique).sum()),
        bank=digest(bank),
        context=digest(path),
        source=digest(old.src.OUT / (split + "-annotations.jsonl.gz")),
    )
    print(split, details, flush=True)
    return features[unique], target[unique], ids[unique], details


def fit():
    OUT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    meta = read(old.src.OUT / "development.json")
    groups = old.src.rosters()
    for key, part in groups.items():
        if (
            len(part) != meta[key]["roster"]
            or digest(old.src.OUT / (key + "-annotations.jsonl.gz")) != meta[key]["sha256"]
        ):
            raise ValueError("Changed development cohort")
    for get in (lambda r: r["id"], lambda r: r["image"]["sha256"], lambda r: r["spatialGroup"]):
        if set(map(get, groups["train"])) & set(map(get, groups["calibration"])):
            raise ValueError("Overlapping development groups")
    x, y, ids, train = dataset("train", groups["train"])
    cx, cy, _, validation = dataset("calibration", groups["calibration"])
    # Limit influence from clusters of similar segments on the same roof.
    weight = (
        np.array([1.0, 3.2, 2.25, 2.25])[y]
        / np.sqrt(1 + 0.25 * x[:, 107])
        / np.maximum(1, (np.bincount(ids)[ids] / 130) ** 0.4)
    )
    clf = HistGradientBoostingClassifier(
        max_iter=112,
        max_depth=6,
        max_leaf_nodes=18,
        learning_rate=0.115,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=724,
    )
    clf.fit(x, y, sample_weight=weight)
    weights = {}
    for k in range(4):
        sub = copy(clf)
        sub._predictors = [(v[k],) for v in clf._predictors]
        sub._baseline_prediction = np.array(clf._baseline_prediction[0, k])
        weights.update({f"c{k}_" + key: v for key, v in export(sub).items()})
    probs = clf.predict_proba(cx)
    np.testing.assert_allclose(model.predict(cx[::37], weights), probs[::37], atol=1e-7)
    validation["confusion"] = confusion_matrix(cy, probs.argmax(1)).tolist()
    write_atomic_npz(model.MODEL.with_suffix(".npz"), weights)
    card = dict(
        version=model.VERSION,
        roles=model.ROLES,
        train=train,
        calibration=validation,
        features=x.shape[1],
        iterations=clf.n_iter_,
        sha256=digest(model.MODEL.with_suffix(".npz")),
    )
    write(model.MODEL.with_suffix(".json"), card)
    write(OUT / "training.json", card)
    print(validation, flush=True)


if __name__ == "__main__":
    fit()
