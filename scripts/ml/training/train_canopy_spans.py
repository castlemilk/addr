"""Fit a restoration probability from train-only evidence and choose abstention on separate roofs."""

import pickle
from collections import Counter

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

from .collect_canopy_spans import bank, record
from .reserve_canopy_spans import OUT, ROOT, confirm, files, read, seal, verify

WEIGHTS = ROOT / "restoration.pkl"
RULE = OUT / "calibration.json"


def describe(d, photo):
    x = d["geometry"].copy()
    if photo:
        x.update(d["appearance"])
    return x


def matrix(options, names, photo):
    a = [describe(o, photo) for o in options]
    v = np.array([[row[k] for k in names] for row in a], dtype="f")
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite proposal")
    return np.round(v, 3)


def fit(rows, photo):
    options = []
    weights = []
    target = []
    for r in rows:
        if r["role"] != "train":
            raise ValueError("Expected train split")
        # Downweight multiple variants of the same geometry. Include
        # actual clipped masks and true setbacks at full strength.
        mass = 0.6 if r["mode"].startswith(("clear", "obscured")) else 1.0
        for z in r["options"]:
            f = z["geometry"]
            if z["veto"]:
                continue
            options.append(z)
            good = (
                z["precision"] >= 0.82
                and z["error"] <= r["initial"] + 0.03
                and (z["error"] <= 0.35 or r["initial"] - z["error"] > 0.08 or f["area"] > 1.6)
            )
            target.append(int(good))
            weights.append(mass * (1.8 if good else 1.0) / max(1, (len(r["options"]) / 10) ** 0.5))
    names = sorted(describe(options[0], photo))
    x = matrix(options, names, photo)
    w = np.asarray(weights)
    w /= np.mean(w)
    # The tree ensemble tolerates rounded geometry. A second family of
    # trees learns interactions between occlusion and eave discontinuity.
    a = ExtraTreesClassifier(
        n_estimators=112,
        min_samples_leaf=7,
        max_features=0.51,
        max_depth=16,
        n_jobs=1,
        random_state=8027,
    )
    b = HistGradientBoostingClassifier(
        max_iter=72,
        max_leaf_nodes=13,
        l2_regularization=4,
        min_samples_leaf=24,
        random_state=8029,
        early_stopping=False,
    )
    a.fit(x, target, sample_weight=w)
    b.fit(x, target, sample_weight=w)
    return dict(names=names, photo=photo, forest=a, boost=b, labels=dict(Counter(target)))


def rank(net, rows):
    options = [o for r in rows for o in r["options"]]
    if not options:
        return [[] for r in rows]
    x = matrix(options, net["names"], net["photo"])
    a = net["forest"].predict_proba(x)[:, 1]
    b = net["boost"].predict_proba(x)[:, 1]
    scores = 0.5 * (a + b) - 0.15 * abs(a - b)
    result = []
    cursor = 0
    for row in rows:
        pool = row["options"]
        order = []
        for j, o in enumerate(pool):
            idx = cursor + j
            if o["veto"]:
                continue
            # Prefer the better supported, narrower repair if scores tie.
            order.append(
                dict(
                    index=j,
                    score=round(float(scores[idx]), 6),
                    forest=round(float(a[idx]), 5),
                    boost=round(float(b[idx]), 5),
                )
            )
        order.sort(key=lambda v: (-v["score"], pool[v["index"]]["geometry"]["area"]))
        cursor += len(pool)
        result.append(order)
    return result


def decide(row, order, threshold, photo):
    if not order:
        return None, "no eligible proposal"
    best = order[0]
    item = row["options"][best["index"]]
    f = item["appearance"]
    if best["score"] < threshold:
        return None, "weak support"
    if photo:
        if f["tree"] < 0.22 and f["roof"] < 0.6:
            return None, "visible gap"
        if f["old_edge"] > 0.68 and f["delta_edge"] < -0.23 and f["old_occluded"] < 0.62:
            return None, "visible fascia"
        if f["cover"] > 0.5 and f["roof"] < 0.35 and f["tree"] < 0.45:
            return None, "separate cover"
    return best["index"], "extend"


def sweep(rows, orders, photo):
    sweep = []
    for limit in [0.34, 0.45, 0.55, 0.62, 0.68, 0.72, 0.76, 0.8, 0.84, 0.88, 0.92, 0.96, 1.01]:
        counts = Counter()
        restored = 0.0
        for r, order in zip(rows, orders, strict=True):
            if r["role"] != "calibration":
                raise ValueError("Expected calibration split")
            idx, _ = decide(r, order, limit, photo)
            if idx is None:
                continue
            o = r["options"][idx]
            counts["changes"] += 1
            if o["precision"] < 0.65:
                counts["bad"] += 1
            if o["error"] <= 0.35 < r["initial"]:
                counts["pass"] += 1
            if r["initial"] <= 0.35 < o["error"]:
                counts["lost"] += 1
            if r["initial"] < 0.001:
                counts["intact"] += 1
            restored += o["geometry"]["area"] - 2 * o["outside"]
        sweep.append(
            dict(
                threshold=limit,
                passes=counts["pass"],
                lost=counts["lost"],
                falseAdd=counts["bad"],
                intact=counts["intact"],
                changed=counts["changes"],
                netM2=round(restored, 3),
            )
        )
    safe = [z for z in sweep if not (z["lost"] or z["falseAdd"] or z["intact"])]
    chosen = max(safe, key=lambda s: (s["passes"], s["netM2"], s["threshold"]))
    return dict(chosen=chosen, options=sweep)


def main():
    verify()
    confirm(read(record("fit"))["files"])
    rows = read(bank("fit"))
    train = [r for r in rows if r["role"] == "train"]
    val = [r for r in rows if r["role"] == "calibration"]
    if {t["key"] for t in train} & {t["key"] for t in val}:
        raise ValueError("Leakage")
    nets = {}
    plans = {}
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in ["geometry", "combined"]:
        net = fit(train, name == "combined")
        nets[name] = net
        plan = sweep(val, rank(net, val), net["photo"])
        plan["weights"] = dict(
            zip(net["names"], net["forest"].feature_importances_.round(6).tolist(), strict=True)
        )
        plans[name] = plan
        print(name, len(train), len(val), net["labels"], plan["chosen"])
    raw = pickle.dumps(nets, protocol=5)
    if not WEIGHTS.exists():
        WEIGHTS.write_bytes(raw)
    if WEIGHTS.read_bytes() != raw:
        raise ValueError("Weights changed")
    seal(
        RULE,
        dict(
            models=plans,
            trainingCounts=nets["combined"]["labels"],
            files=files(__file__, record("fit"), WEIGHTS),
        ),
    )


if __name__ == "__main__":
    main()
