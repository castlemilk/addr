"""Cross-check broad roof-form predictions with a colour-independent view of relief."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from ..roof_terrace_evidence import RoofImage
from ..roof_terrace_weights import probabilities
from . import terrace_samples as data
from .fit_terrace_routing import FAMILIES, freeze
from .small_eave_returns import read, shell, write


def evidence(job):
    split, tile = job
    cv2.setNumThreads(1)
    folder = data.WORK / split / tile
    answers = read(folder / "answers.json")
    with np.load(data.WORK / "family-weights.npz", allow_pickle=False) as f:
        weights = dict(f)
    result = []
    for row in read(folder / "inputs.json"):
        uid, g = row["id"], row["g"]
        label = FAMILIES.index(data.surface_label(np.array(answers[uid]["mesh"]))[0])
        photo, peers = data.bank.aerial.photographs(folder, row)
        vals = []
        for im in [photo, *peers]:
            reader = RoofImage(im, shell(row), g)
            x = reader.features()
            if x is None:
                break
            vals.append(
                (float(probabilities("family", x, weights)[0, 0]), reader.relief_features())
            )
        if vals:
            result.append((tile, uid, label, vals))
    return result


def fit():
    jobs = [("train", t) for t in data.TRAIN] + [
        (s, t) for s in ("validation", "calibrationextra") for t in data.CALIBRATE
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(evidence, jobs))
    train = [row for p in parts[: len(data.TRAIN)] for row in p]
    validation = [row for p in parts[len(data.TRAIN) :] for row in p]
    if len({r[1] for r in train + validation}) != len(train) + len(validation):
        raise ValueError("Duplicated family-calibration building")
    x = np.stack([f for _, _, _, v in train for _, f in v])
    y = [label == 0 for _, _, label, v in train for _ in v]
    weight = [1 / len(v) for _, _, _, v in train for _ in v]
    tree = ExtraTreesClassifier(
        n_estimators=96,
        min_samples_leaf=3,
        max_depth=10,
        max_features=0.8,
        class_weight="balanced",
        random_state=206,
    )
    tree.fit(x, y, sample_weight=weight)
    pack = freeze(tree, "relief")
    np.savez_compressed(data.WORK / "relief-weights.npz", **pack)
    samples = []
    for tile, uid, label, views in validation:
        form = np.array([f for f, _ in views])
        relief = probabilities("relief", np.stack([r for _, r in views]), pack)[:, 1]
        samples.append((tile, uid, label, list(form), list(relief)))
    # Select on roofs, not dates. Use the same cross-check for a single capture and a registered pair.
    # A threshold pair must preserve every pitched calibration roof in both modes.
    labs = np.array([r[2] for r in samples])
    start = np.array([[r[3][0], r[4][0]] for r in samples])
    average = np.array([[np.mean(r[3]), np.mean(r[4])] for r in samples])
    options = []
    for a in np.arange(0.54, 0.991, 0.02):
        # Each expert must independently vote for low slope. Validation can tighten
        # this agreement, but cannot turn a vote for pitch into consent to flatten a roof.
        for b in np.arange(0.50, 0.991, 0.025):
            one = (start[:, 0] >= a) & (start[:, 1] >= b)
            both = (average[:, 0] >= a) & (average[:, 1] >= b)
            selected = one | both
            if selected[labs == 2].any() or selected[labs == 1].mean() > 0.055:
                continue
            correct = int(one[labs == 0].sum() + both[labs == 0].sum())
            options.append(
                (correct, -int(selected[labs == 1].sum()), float(a + b), float(a), float(b))
            )
    if not options:
        raise ValueError("No reliable roof-family decision on calibration")
    _, _, _, a, b = max(options)
    # Keep a small probability margin for measurement and viewpoint changes.
    a, b = round(a + 0.02, 3), round(b + 0.025, 3)
    keep = (average[:, 0] >= a) & (average[:, 1] >= b)
    report = dict(
        trainRoofs=len(train),
        validationRoofs=len(validation),
        validationByClass=dict(Counter(FAMILIES[v] for v in labs)),
        familyCut=a,
        reliefCut=b,
        validationAtCut=np.bincount(labs[keep], minlength=3).tolist(),
    )
    # In an unresolved roof, an apparent line needs stronger local support when
    # both experts see little pitch. Calibrate on real folds and decoys on
    # geographically separate roofs, preserving folds retained by the prior threshold.
    from .fit_terrace_routing import matrix

    fold_x, fold_y, owners = matrix("validation", "fold")
    risk = {r[1]: np.mean(r[3]) * np.mean(r[4]) for r in samples}
    with np.load(data.WORK / "fold-weights.npz", allow_pickle=False) as weights:
        support = probabilities("fold", fold_x, weights)[:, 1]
    prior = float(read(data.WORK / "fold-fit.json")["foldCut"])
    conditional = support * (1 - np.array([risk.get(uid, 0) for uid in owners]))
    protected = (fold_y == 1) & (support >= prior)
    # Use all the checked positives, including those on mixed roofs. Untyped
    # or ambiguous features contribute no evidence for suppressing a fold.
    cut = min(prior, float(conditional[protected].min()) - 1e-6)
    report.update(
        localFoldCut=cut,
        protectedFolds=int(protected.sum()),
        calibrationExtraRejectedDecoys=int(
            ((fold_y == 0) & (support >= prior) & (conditional < cut)).sum()
        ),
    )
    write(data.WORK / "relief-fit.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    fit()
