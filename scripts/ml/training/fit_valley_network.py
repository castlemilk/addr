"""Fit a native-seam valley head, then select drawing thresholds on separate geography."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import roof_valley_network as model
from ..scene_training import atomic_json
from .continuity_cases import cases
from .edit_crest_weights import proximity
from .measure_line_continuity import metrics
from .prepare_direct_valleys import digest
from .prepare_roof_crests import jobs
from .train_valley_branches import export

WORK = Path(".run/roof-valleys-v13")
REPORT = Path("docs/mooroolbark-residential/roof-valleys-v13")
STATES = ("matched", "wrong", "drawn", "coveredM")
CUTS = np.r_[np.arange(0.20, 1, 0.025).round(3), 1.01]


def case_keys(job, ids):
    return [(("Bern" if job[1].endswith("bern") else "Christchurch"), str(uid)) for uid in ids]


def training_area(job):
    cv2.setNumThreads(1)
    xx, yy, ids = [], [], []
    count = 0
    for uid, photo, roof, g, refs, classify in cases(job):
        ids.append(uid)
        pts, x = model.observations(photo, roof, g)
        if not len(x):
            continue
        if classify is None:
            y = proximity(pts, refs["valley"], g).astype(int)
        else:
            cls = classify(pts)
            y = np.where(cls < 0, -1, cls == 3)
        count += int((y < 0).sum())
        xx.append(x[y >= 0])
        yy.append(y[y >= 0])
    print("train", job, len(ids), flush=True)
    return np.concatenate(xx), np.concatenate(yy), case_keys(job, ids), count


def train(workers):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    with ProcessPoolExecutor(workers) as pool:
        areas = list(pool.map(training_area, jobs("train")))
    x = np.concatenate([a[0] for a in areas])
    y = np.concatenate([a[1] for a in areas])
    ids = sorted(key for a in areas for key in a[2])
    if len(ids) != len(set(ids)):
        raise ValueError("Training roofs occur more than once")
    # Balance the rare valley class during fitting. Calibrate the scores on natural prevalence.
    clf = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=15,
        max_depth=5,
        min_samples_leaf=32,
        l2_regularization=3,
        early_stopping=False,
        learning_rate=0.075,
        random_state=1313,
    )
    with threadpool_limits(limits=3):
        clf.fit(x, y, sample_weight=np.where(y, 4.0, 1.0))
        weights = export(clf)
        sample = x[:: max(1, len(x) // 500)]
        if not np.allclose(
            model.valley_branches.probabilities(sample, weights),
            clf.predict_proba(sample)[:, 1],
            atol=1e-8,
        ):
            raise ValueError("Portable valley model differs from fit")
    np.savez(WORK / "weights.npz", **weights)
    atomic_json(
        WORK / "training.json",
        dict(
            areas=jobs("train"),
            roofs=len(ids),
            ids=ids,
            positive=int(y.sum()),
            negative=int((y == 0).sum()),
            unlabelled=sum(a[3] for a in areas),
            sourceSha256=digest(model.__file__),
        ),
    )


def validation_counts(rows, refs, g, classify, cache):
    s = metrics(refs, rows, "valley", g, classify is None, classify, cache)[0]
    return np.array([s[k] for k in STATES])


def validation_area(job):
    cv2.setNumThreads(1)
    with np.load(WORK / "weights.npz", allow_pickle=False) as bag:
        weights = dict(bag)
    diffs = np.zeros((2, len(CUTS), len(STATES)))
    ids = []
    for uid, photo, roof, g, refs, classify in cases(job):
        ids.append(uid)
        base = model.parent.predict(photo, roof, g)
        pts, x = model.observations(photo, roof, g)
        if not len(x):
            continue
        scores = model.valley_branches.probabilities(x, weights)
        cache = {}
        for i, (layer, limit) in enumerate(((base, 2), (base["reviewCrests"], 3))):
            proposed = model.additions(pts, scores, layer, g, CUTS[0], limit)
            if not proposed:
                continue

            old = validation_counts(layer["lines"], refs, g, classify, cache)
            for n, r in enumerate(proposed, 1):
                changes = (
                    validation_counts(layer["lines"] + proposed[:n], refs, g, classify, cache) - old
                )
                here = (CUTS <= r["score"]) & (
                    CUTS > (proposed[n]["score"] if n < len(proposed) else -1)
                )
                diffs[i, here] += changes
    print("validation", job, len(ids), flush=True)
    return diffs, case_keys(job, ids)


def calibrate(workers):
    data = json.loads((WORK / "training.json").read_bytes())
    if data["sourceSha256"] != digest(model.__file__):
        raise ValueError("Candidate generator changed after training")
    with ProcessPoolExecutor(workers) as pool:
        areas = list(pool.map(validation_area, jobs("validation")))
    ids = sorted(uid for _, keys in areas for uid in keys)
    fitted = set(map(tuple, data.pop("ids")))
    if len(ids) != len(set(ids)) or fitted.intersection(ids):
        raise ValueError("Training and validation are not disjoint")
    diffs = sum(a[0] for a in areas)
    regions = {
        region: sum(a[0] for a in areas if a[1] and a[1][0][0] == region)
        for region in ("Bern", "Christchurch")
    }
    limits = []
    # Swiss roofs are exhaustively surveyed. Laser samples cannot adjudicate every
    # NZ seam. Track unsupported suggestions explicitly, with a separate budget.
    for tier, (required, max_wrong, max_unknown) in enumerate(
        ((1.0, 0.0, 0.008), (0.66, 0.006, 0.025))
    ):
        possible = []
        for i, (matched, wrong, drawn, metres) in enumerate(diffs[tier]):
            if (
                drawn > 0
                and matched >= 5
                and matched >= required * (matched + wrong)
                and wrong <= max_wrong * len(ids)
                and drawn - wrong - matched <= max_unknown * len(ids)
                and metres > 0
                and all(
                    a[tier, i, 1] <= 1 + 0.006 * sum(u[0] == name for u in ids)
                    for name, a in regions.items()
                )
                and (not tier or CUTS[i] <= limits[0])
            ):
                possible.append((matched, -wrong, CUTS[i]))
        limits.append(float(max(possible)[-1]) if possible else (limits[0] if tier else 1.01))
    weights = WORK / "weights.npz"
    sha = digest(weights)
    name = f"direct-roof-valleys-v13-{sha[:16]}.npz"
    dest = model.REGISTRATION.with_name(name)
    if not dest.exists():
        dest.write_bytes(weights.read_bytes())
    if digest(dest) != sha:
        raise ValueError("Valley release weights disagree")
    data.update(idsSha256=digest(WORK / "training.json"))
    card = dict(
        version=model.VERSION,
        features=model.FEATURES,
        checkpointSha256=sha,
        weightsFile=name,
        sourceSha256=digest(model.__file__),
        parentRegistrationSha256=digest(model.parent.REGISTRATION),
        inputs={
            p.name: digest(p)
            for p in (model.optical.WEIGHTS, model.fold_valleys.WEIGHTS, model.direct.REGISTRATION)
        },
        automatic=limits[0],
        review=limits[1],
        automaticLimit=2,
        reviewLimit=3,
        training=data,
        validation=dict(
            roofs=len(ids),
            areas=jobs("validation"),
            fields=STATES,
            cuts=CUTS.tolist(),
            differences=diffs.round(6).tolist(),
            byRegion={k: v.round(6).tolist() for k, v in regions.items()},
        ),
    )
    atomic_json(WORK / "dev-ids.json", dict(train=sorted(fitted), validation=ids))
    atomic_json(model.REGISTRATION, card)
    print("Chosen", [(t, diffs[i, list(CUTS).index(t)].tolist()) for i, t in enumerate(limits)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "calibrate"])
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    (train if args.action == "train" else calibrate)(args.workers)
