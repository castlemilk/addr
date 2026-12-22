"""Select moves on calibration only. Score level separation independently of full footprint."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from .. import roof_eave_actions as actions
from . import sample_eave_realign as samples
from .reserve_eave_realign import OUT, SEED, WORK, data, digest, read, save

LOCK = OUT / "selection.json"
WEIGHTS = WORK / "selector.joblib"


def options(batch):
    result = []
    for row in batch:
        choices, shift = actions.alternatives(row)
        result.append(
            dict(
                code=row["code"],
                kind=row["kind"],
                g=row["g"],
                p=row["p"],
                options=choices,
                shift=shift,
            )
        )
    return result


def assignments(group):
    if group not in ("train", "calibration"):
        raise ValueError("No evaluation labels for fitting")
    sets = data(group)
    byid = {r["input"]["id"]: (j, r) for j, r in enumerate(sets)}
    rows = joblib.load(WORK / (group + ".joblib"))
    batches = []
    with ProcessPoolExecutor(4) as pool:
        for i, batch in enumerate(pool.map(options, rows, chunksize=10)):
            if i % 300 == 0:
                print(group, i)
            if not batch:
                continue
            j, r = byid[batch[0]["code"]]
            for entry, (tag, p, y) in zip(batch, samples.variants(r, j, group), strict=True):
                if entry["kind"] != tag or not entry["p"].equals(p):
                    raise ValueError("Different training perturbation")
                marks = []
                for a in entry["options"]:
                    positive = 0
                    if tag not in ("intact", "shift") and a.kind == "side":
                        cut = p - a.q
                        negative = cut.intersection(y).area / max(1e-6, cut.area)
                        gain = (
                            p.symmetric_difference(y).area - a.q.symmetric_difference(y).area
                        ) / cut.area
                        positive = float(negative < 0.25 and gain > 0.4)
                    if tag == "shift" and a.kind == "rigid":
                        outside = a.q - p
                        cut = p - a.q
                        positive = float(
                            (outside - y).area < 0.25 * outside.area
                            and cut.intersection(y).area < 0.25 * cut.area
                        )
                    marks.append(int(positive))
                batches.append(dict(entry, marks=marks))
    return batches


def task(row, o):
    return "upper" if row["kind"] == "upper" else o.kind


def train(batches):
    multiple = {r["code"] for r in batches if r["kind"] == "upper"}
    heads = {}
    for name in ["rigid", "side", "upper"]:
        features = []
        labels = []
        for row in batches:
            for o, y in zip(row["options"], row["marks"], strict=True):
                goal = task(row, o)
                if name == "upper":
                    if o.kind != "side" or row["kind"] not in ("intact", "upper"):
                        continue
                    # Use the upper target once on a multi-level example.
                    if row["kind"] == "intact" and row["code"] in multiple:
                        continue
                elif goal != name:
                    continue
                features.append(o.vector)
                labels.append(y)
        clf = ExtraTreesClassifier(
            n_estimators=96, max_depth=16, min_samples_leaf=5, random_state=SEED, n_jobs=4
        )
        print(name, len(labels), sum(labels))
        clf.fit(np.vstack(features), labels)
        clf.n_jobs = 1
        heads[name] = clf
    return heads


def predict(batch, heads):
    for r in batch:
        for k in heads:
            r[k] = np.full(len(r["options"]), -1.0)
    for name, model in heads.items():
        index = [
            (r, i, s)
            for r in batch
            for i, s in enumerate(r["options"])
            if (s.kind == name or (name == "upper" and s.kind == "side"))
        ]
        if index:
            estimates = model.predict_proba(np.vstack([a.vector for _, _, a in index]))[:, 1]
            for (r, i, _), s in zip(index, estimates, strict=True):
                r[name][i] = s


def calibrate(batch, name):
    result = []
    upper = {r["code"] for r in batch if r["kind"] == "upper"}
    best = []
    for row in batch:
        if name == "upper":
            if row["kind"] not in ("intact", "upper") or (
                row["kind"] == "intact" and row["code"] in upper
            ):
                continue
        elif row["kind"] == "upper":
            continue
        if len(row[name]):
            i = int(row[name].argmax())
            if row[name][i] >= 0:
                best.append((float(row[name][i]), row["marks"][i], row["kind"]))
    for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.90, 0.95, 0.975, 0.99, 1.01]:
        selected = [(y, k) for v, y, k in best if v >= t]
        good = sum(y for y, k in selected)
        bad = len(selected) - good
        intact = sum(k == "intact" for y, k in selected)
        result.append(dict(threshold=t, supported=good, bad=bad, intact=intact))
    choice = max(result, key=lambda x: x["supported"] - 10 * x["bad"] - 60 * x["intact"])
    return dict(runs=result, chosen=choice)


def load():
    report = read(LOCK)
    if any(digest(Path(k)) != v for k, v in report["files"].items()):
        raise ValueError("Changed model")
    return joblib.load(WEIGHTS), {
        k: v["chosen"]["threshold"] for k, v in report["calibration"].items()
    }


def main():
    if LOCK.exists():
        raise ValueError("Frozen")
    train_set = assignments("train")
    models = train(train_set)
    val = assignments("calibration")
    predict(val, models)
    runs = {k: calibrate(val, k) for k in models}
    joblib.dump(models, WEIGHTS, compress=2)
    save(
        LOCK,
        dict(
            calibration=runs,
            files={
                str(p): digest(p)
                for p in [
                    WEIGHTS,
                    Path(__file__),
                    Path(actions.__file__),
                    Path(samples.__file__),
                    Path(samples.m.__file__),
                    WORK / "train.joblib",
                    WORK / "calibration.joblib",
                    samples.trained.META,
                ]
            },
        ),
    )
    for k in models:
        print(k, runs[k]["chosen"])


if __name__ == "__main__":
    main()
