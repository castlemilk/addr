"""Learn which eave extensions restore the obscured corner on separate buildings."""

import pickle

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from . import rank_eave_intersections as ranking
from . import samples_eave_intersections as samples
from .reserve_eave_intersections import OUT, ROOT, SPLIT, digest, read, seal

FIT = OUT / "training.json"
MODEL = ROOT / "intersections.pkl"


def labels(q, baseline):
    clean = q["precision"] >= 0.93 and not q["cut"]
    harm = q["precision"] < 0.65 or q["cut"] or q["delta"] < -0.1
    # Blend a hard accuracy target with partial credit for substantial local restoration.
    return [
        int(clean and q["gap"] <= 0.35),
        np.clip(q["delta"] / max(0.35, baseline), -1, 1) * q["precision"],
        int(harm),
    ]


def fit(batch):
    train = [z for z in batch if z["role"] == "train"]
    pairs = [(r, z) for r in train for z in r["opts"]]
    y = np.array([labels(z, r["gap"]) for r, z in pairs])
    weights = np.array(
        [(1.6 if r["mode"] == "intact" else 1.0) / max(len(r["opts"]), 3) ** 0.5 for r, z in pairs]
    )
    models = []
    for vision in (False, True):
        x = np.asarray([ranking.inputs(q, vision) for r, q in pairs])
        if not np.isfinite(x).all():
            raise ValueError("features")
        m = ExtraTreesRegressor(
            n_estimators=192,
            min_samples_leaf=4,
            max_features=0.55,
            n_jobs=3,
            random_state=17730 + int(vision),
        )
        m.fit(x, y, sample_weight=weights)
        m.n_jobs = 1
        models.append(m)
    return models


def predict(rows, models):
    opts = [a for r in rows for a in r["opts"]]
    scores = iter(ranking.scores(opts, models))
    return [[next(scores) for _ in r["opts"]] for r in rows]


def calibrate(rows, models):
    predictions = predict(rows, models)
    base = []
    for r, v in zip(rows, predictions, strict=True):
        _, all_choices = ranking.select(r, v, {"threshold": -5, "photo": 0})
        base.append([z for z in all_choices if not z["reason"]])
    sweep = []
    for photo in [0, 0.25, 0.5, 0.75, 1]:
        for t in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.9, 1.01]:
            active = []
            for r, c in zip(rows, base, strict=True):
                if not c:
                    continue
                s, i = max(((1 - photo) * z["geo"] + photo * z["photo"], z["idx"]) for z in c)
                if s >= t:
                    active.append((r, r["opts"][i]))
            sweep.append(
                dict(
                    photo=photo,
                    threshold=t,
                    changed=len(active),
                    restored=sum(r["gap"] > 0.35 >= z["gap"] for r, z in active),
                    intact=sum(r["mode"] == "intact" for r, z in active),
                    falseAdd=sum(z["precision"] < 0.65 for r, z in active),
                    falseCut=sum(z["cut"] for r, z in active),
                    lost=sum(z["delta"] < 0 for r, z in active),
                    gain=round(sum(z["delta"] for r, z in active), 5),
                )
            )
    acceptable = [
        z for z in sweep if not (z["lost"] or z["falseAdd"] or z["falseCut"] or z["intact"])
    ]
    best = max(
        acceptable, key=lambda z: (z["restored"], z["gain"], z["threshold"], -abs(z["photo"] - 0.5))
    )
    return sweep, best


def main():
    dev = read(samples.DEV)
    for k, v in dev["files"].items():
        if digest(k) != v:
            raise ValueError(k)
    rows = dev["rows"]
    models = fit(rows)
    valid = [r for r in rows if r["role"] == "calibration"]
    sweep, rule = calibrate(valid, models)
    print("choice", rule)
    ROOT.mkdir(exist_ok=True, parents=True)
    if not MODEL.exists():
        MODEL.write_bytes(pickle.dumps(models, protocol=5))
    if FIT.exists() and digest(MODEL) != read(FIT)["files"][str(MODEL)]:
        raise ValueError("weights")
    loaded = pickle.loads(MODEL.read_bytes())
    if predict(valid, loaded) != predict(valid, models):
        raise ValueError("estimator drift")
    counts = {}
    for group in ("train", "calibration"):
        items = [r for r in rows if r["role"] == group]
        counts[group] = dict(
            roofs=len(set(x["id"] for x in items)),
            windows=len(set(x["sha"] for x in items)),
            inputs=len(items),
            alternatives=sum(len(r["opts"]) for r in items),
            intact=sum(r["mode"] == "intact" for r in items),
        )
    print(counts)
    seal(
        FIT,
        dict(
            counts=counts,
            rule=rule,
            sweep=sweep,
            files={
                str(k): digest(k)
                for k in [
                    __file__,
                    samples.DEV,
                    samples.geom.__file__,
                    ranking.__file__,
                    MODEL,
                    SPLIT,
                    samples.__file__,
                ]
            },
        ),
    )


def load():
    fitted = read(FIT)
    for f, h in fitted["files"].items():
        if digest(f) != h:
            raise ValueError("Mismatched file " + f)
    return pickle.loads(MODEL.read_bytes()), fitted["rule"]


if __name__ == "__main__":
    main()
