"""Fit the section verifier on photos and freeze its threshold before local review."""

from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import train_footprint_parts as parts
from .select_patch_support import infer
from .train_attached_sections import (
    OUT,
    PREVIOUS,
    SOURCE,
    WORK,
    digest,
    load_group,
    split_check,
    write,
)
from .train_interior_valleys import export


def expanded(key, splits):
    rows, x, y = load_group(key, splits)
    # Reuse measured lower-level attachments and hard negatives from the
    # same training tiles, including roofs beside drives and shadows.
    prior, labels = parts.data(key)
    keep = (labels[:, 5] >= 18) | (labels[:, 1] == 2)
    prior = prior[keep]
    labels = labels[keep]
    return rows, x, y, prior, labels


def fit():
    splits = split_check()
    rows, x, y, strips, labels = expanded("train", splits)
    use = (y >= 0.90) | (y < 0.65)
    target = np.r_[labels[:, 1] > 0, y[use] >= 0.90]
    inputs = np.vstack([strips, x[use]])
    weights = np.r_[np.where(labels[:, 1] == 2, 3.0, 1.0), np.where(y[use] < 0.65, 5.0, 2.0)]
    model = HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.084,
        l2_regularization=3,
        max_leaf_nodes=15,
        min_samples_leaf=24,
        random_state=914,
        early_stopping=False,
    )
    model.fit(inputs, target, sample_weight=weights)
    net = export(model)
    # No IDs or local scores are used to set the operating point.
    cases, val, score, negative, label = expanded("calibration", splits)
    z = infer(val, net)
    np.testing.assert_allclose(z, model.predict_proba(val)[:, 1], atol=1e-6)
    background = infer(negative[label[:, 1] == 0], net)
    # Require very high specificity on difficult strips and no false
    # additions on the actual calibration proposals at the 65% rule.
    floor = max(
        0.90, np.quantile(background, 0.998, method="higher"), np.max(z[score < 0.65], initial=0.0)
    )
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "sections.npz"
    np.savez_compressed(path, **net)
    indices = np.repeat(np.arange(len(rows)), [r["count"] for r in rows])[use]
    extra = {rows[i]["uid"] for i in indices}
    # Sparse source indices are preserved through tile splitting.
    training = {idx: r["input"]["id"] for idx, r in parts.roster("train")}
    used = {training[int(i)] for i in set(labels[:, 0])}
    checks = {idx: r["input"]["id"] for idx, r in parts.roster("calibration")}
    val_ids = {checks[int(i)] for i in set(label[label[:, 1] == 0, 0])}
    val_ids.update(r["uid"] for r in cases if r["count"])
    if not extra.issubset(set(training.values())) or val_ids.intersection(used | extra):
        raise ValueError("Leak across survey splits")
    stats = dict(
        trainRoofs=len(used | extra),
        calibrationRoofs=len(val_ids),
        examples=len(target),
        measuredLevelExamples=int(sum(labels[:, 1] == 2)),
        generatedSearchExamples=len(indices),
        threshold=float(floor),
        calibration=dict(
            candidates=len(z),
            negativeExamples=len(background),
            accepted=int(sum(z > floor)),
            unsafe=int(sum((z > floor) & (score < 0.65))),
            stripFalse=int(sum(background > floor)),
        ),
        parent=digest(PREVIOUS / "model.json"),
        weights=digest(path),
        code=digest(SOURCE),
        extraction=digest(Path(__file__).with_name("train_attached_sections.py")),
        fit=digest(Path(__file__)),
        inputs={
            k: dict(search=digest(WORK / (k + ".npz")), strips=digest(parts.WORK / (k + ".npz")))
            for k in ("train", "calibration")
        },
        splits=splits,
    )
    write(OUT / "model.json", stats)
    print({k: v for k, v in stats.items() if k not in ("inputs", "splits")})


if __name__ == "__main__":
    fit()
