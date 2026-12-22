"""Select a single supported proposal or retain the original. Thresholds use calibration only."""

import pickle
from collections import Counter

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .collect_run_offsets import DEV
from .reserve_run_offsets import OUT, ROOT, digest, read, seal
from .train_run_offsets import META

RULES = OUT / "selection.json"
MODEL = ROOT / "choice.pkl"


def features(offer):
    v = offer["quality"]
    return [v[k] for k in sorted(v)] + [
        int(offer["kind"] == key)
        for key in ("rigid", "side", "independent", "connected", "anchor", "stable", "corners")
    ]


def train(rows):
    xx = []
    yy = []
    weights = []
    for row in rows:
        b = row["base"]
        for offer in row["choices"]:
            q = offer["target"]
            harmful = (
                q["falseAdd"] or q["falseCut"] or q["iou"] < b["iou"] or q["gap"] > b["gap"] + 0.02
            )
            better = q["iou"] > b["iou"] and q["gap"] <= b["gap"] + 0.01 and not harmful
            corrected = b["gap"] > 0.35 >= q["gap"] and better
            xx.append(features(offer))
            yy.append(
                [float(better), float(corrected), np.clip(q["net"] / 6, -1, 1), float(harmful)]
            )
            weights.append(
                (2.3 if row["mode"] in ("native", "intact") else 1) / np.sqrt(len(row["choices"]))
            )
    model = ExtraTreesRegressor(
        n_estimators=160, max_features=0.62, min_samples_leaf=4, random_state=22562, n_jobs=2
    )
    model.fit(xx, yy, sample_weight=weights)
    model.n_jobs = 1
    return model, len(xx)


def rank(rows, model):
    xx = [features(o) for r in rows for o in r["choices"]]
    if not xx:
        return
    pred = iter(model.predict(xx))
    for row in rows:
        for o in row["choices"]:
            better, hit, gain, harm = next(pred)
            o["score"] = float(0.56 * better + 0.33 * hit + 0.11 * gain - 0.80 * harm)
            o["risk"] = float(harm)


def pick(row, threshold):
    attempts = row["choices"]
    if not attempts:
        return None, row["skip"] or "no proposal"
    i = max(range(len(attempts)), key=lambda j: attempts[j]["score"])
    o = attempts[i]
    if o.get("block"):
        return None, o["block"]
    if o["score"] < threshold:
        return None, "uncertain"
    return i, "move"


def evaluate(rows, threshold):
    counts = Counter()
    gain = 0.0
    for row in rows:
        i, _ = pick(row, threshold)
        if i is None:
            continue
        q = row["choices"][i]["target"]
        b = row["base"]
        gain += q["iou"] - b["iou"]
        counts.update(
            dict(
                changes=1,
                passed=int(q["gap"] <= 0.35 < b["gap"]),
                lost=int(q["gap"] > 0.35 >= b["gap"]),
                falseAdd=int(q["falseAdd"]),
                falseCut=int(q["falseCut"]),
                worse=int(q["iou"] < b["iou"]),
                intact=int(row["mode"] == "intact"),
                native=int(row["mode"] == "native"),
            )
        )
    return dict(threshold=float(threshold), gain=round(gain, 6), **counts)


def main():
    data = read(DEV)
    for k, h in data["files"].items():
        if digest(k) != h:
            raise ValueError(k)
    model, n = train(data["train"])
    if not MODEL.exists():
        MODEL.write_bytes(pickle.dumps(model, protocol=5))
    loaded = pickle.loads(MODEL.read_bytes())
    val = data["calibration"]
    x = [features(o) for r in val for o in r["choices"]]
    if not np.array_equal(model.predict(x), loaded.predict(x)):
        raise ValueError("Reload drift")
    rank(val, loaded)
    sweep = [evaluate(val, t / 100) for t in range(0, 106, 2)]
    safe = [
        r
        for r in sweep
        if not any(r.get(d) for d in ["lost", "worse", "falseAdd", "falseCut", "intact"])
    ]
    chosen = max(
        safe, key=lambda r: (r.get("passed", 0), r["gain"], r.get("native", 0), r["threshold"])
    )

    def describe(rows):
        return dict(
            views=len(rows),
            modes=dict(Counter(r["mode"] for r in rows)),
            eligible=sum(bool(r["choices"]) for r in rows if r["mode"] == "native"),
        )

    print(n, describe(data["train"]), describe(val))
    print(sweep[0], chosen)
    seal(
        RULES,
        dict(
            files={str(f): digest(f) for f in (DEV, MODEL, META, __file__)},
            sweep=sweep,
            train=describe(data["train"]),
            calibration=describe(val),
            rule=chosen,
            columns=sorted(val[0]["choices"][0]["quality"]),
        ),
    )


def load():
    rules = read(RULES)
    for k, h in rules["files"].items():
        if digest(k) != h:
            raise ValueError(k)
    return pickle.loads(MODEL.read_bytes()), rules["rule"]["threshold"]


if __name__ == "__main__":
    main()
