"""Train and calibrate on separate physical roofs. No benchmark items here."""

import pickle
from collections import Counter

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from . import collect_eave_pivots as collect
from .reserve_eave_pivots import OUT, ROOT, confirm, files, read, seal, verify

RULES = OUT / "selection.json"
WEIGHTS = ROOT / "changes.pkl"


def family(o):
    delta = o["x"]["delta"]
    if delta < 0:
        return "remove"
    if delta > 0:
        return "insert"
    return "hinge"


def label(r, o):
    b = r["base"]
    t = o["y"]
    hurt = bool(
        t["falseAdd"] or t["falseCut"] or t["iou"] < b["iou"] - 1e-5 or t["gap"] > b["gap"] + 0.055
    )
    if r["mode"] in ("intact", "shift"):
        return [0, 0, 1, -1]
    good = t["net"] > 0.05 and t["gap"] <= b["gap"] + 0.015 and not hurt
    passed = t["gap"] <= 0.35 < b["gap"] and not hurt
    frac = np.clip(t["net"] / (abs(t["net"]) + 2 * t["loss"] + 0.15), -1, 1)
    return [float(good), float(passed), int(hurt), float(frac)]


def vector(o, names):
    x = o["x"]
    return [x[k] for k in names]


def train(rows, names):
    x, y, w = [], [], []
    for r in rows:
        n = max(1, len(r["offers"]))
        for o in r["offers"]:
            v = label(r, o)
            x.append(vector(o, names))
            y.append(v)
            # Prevent long and noisy outlines from dominating short, easy-to-harm eaves.
            w.append(
                (1 + 1.45 * v[0] + v[1])
                * (1.35 if r["mode"] in ("native", "intact") else 1)
                / np.sqrt(n)
            )
    model = ExtraTreesRegressor(
        n_estimators=112,
        max_features=0.6,
        max_depth=18,
        min_samples_leaf=4,
        random_state=1433,
        n_jobs=2,
    )
    model.fit(np.asarray(x, dtype=np.float32), np.asarray(y), sample_weight=w)
    return model


def rate(rows, names, net):
    offers = [o for r in rows for o in r["offers"]]
    if not offers:
        return
    x = np.asarray([vector(o, names) for o in offers], dtype="f")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite feature")
    preds = net.predict(x)
    for o, (good, solved, harm, gain) in zip(offers, preds, strict=True):
        o.update(
            score=float(0.55 * good + 0.3 * solved + 0.15 * gain - 0.9 * harm),
            risk=float(harm),
            simple=o["x"]["gain3"] - 0.035 * o["x"]["distance"],
        )


def best(row, key="score"):
    return max(range(len(row["offers"])), key=lambda j: row["offers"][j][key], default=None)


def assessment(rows, threshold, key="score", only=None):
    c = Counter()
    gain = 0.0
    for r in rows:
        ix = best(r, key)
        if ix is None:
            continue
        o = r["offers"][ix]
        if o[key] < threshold or (only and family(o) != only):
            continue
        v = label(r, o)
        c["changes"] += 1
        c["good"] += int(v[0])
        c["passed"] += int(v[1])
        c["native"] += int(r["mode"] == "native")
        c["fixed"] += int(r["mode"] in ("intact", "shift"))
        c["harm"] += int(v[2])
        c["falseAdd"] += int(o["y"]["falseAdd"])
        c["falseCut"] += int(o["y"]["falseCut"])
        gain += o["y"]["iou"] - r["base"]["iou"]
    return dict(threshold=float(threshold), overlapGain=round(gain, 6), **c)


def calibrate(rows, key, only=None):
    curve = [assessment(rows, v / 100, key, only) for v in range(0, 103, 2)]
    safe = [q for q in curve if q.get("harm", 0) == 0 and q.get("fixed", 0) == 0]
    rule = max(
        safe, key=lambda q: (q.get("passed", 0), q.get("good", 0), q["overlapGain"], q["threshold"])
    )
    return dict(rule=rule, sweep=curve)


def main():
    verify()
    confirm(read(collect.LOG)["files"])
    data = pickle.loads(collect.DATA.read_bytes())
    trainset = data["train"]
    val = data["validation"]
    assert not {r["key"] for r in trainset} & {r["key"] for r in val}
    names = sorted(next(o for r in trainset for o in r["offers"])["x"])
    net = train(trainset, names)
    if not WEIGHTS.exists():
        WEIGHTS.write_bytes(pickle.dumps(net, protocol=5))
    check = pickle.loads(WEIGHTS.read_bytes())
    rate(val, names, net)
    before = [o["score"] for r in val for o in r["offers"]]
    rate(val, names, check)
    np.testing.assert_allclose(before, [o["score"] for r in val for o in r["offers"]], atol=1e-9)
    trial = {k: calibrate(val, "score", k) for k in ("insert", "remove", "hinge")}
    trial["pooled"] = calibrate(val, "score")
    trial["simple"] = calibrate(val, "simple")
    summary = {k: dict(Counter(t["mode"] for t in rows)) for k, rows in data.items()}
    for k, v in trial.items():
        print(k, v["rule"], "open", v["sweep"][0])
    print(summary)
    # A family cannot lower the pooled threshold or bypass a poor top choice.
    rules = {
        k: max(trial[k]["rule"]["threshold"], trial["pooled"]["rule"]["threshold"])
        for k in ("insert", "remove", "hinge")
    }
    seal(
        RULES,
        dict(
            files=files(collect.LOG, WEIGHTS, __file__),
            columns=names,
            validation=trial,
            thresholds=rules,
            distribution=summary,
            importance=dict(zip(names, net.feature_importances_.tolist(), strict=True)),
        ),
    )


if __name__ == "__main__":
    main()
