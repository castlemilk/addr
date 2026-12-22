"""Train the shape decision and a separate risk estimate. Only use the calibration partition to set limits."""

import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from . import collect_eave_bearings as coll
from . import parts_eave_bearings as extra
from .reserve_eave_bearings import OUT, ROOT, confirm, files, read, seal, verify

MODEL = ROOT / "bearings.pkl"
RULES = OUT / "rules.json"
PRESERVE = {"intact", "camera", "shift"}


def targets(r, o):
    b, y = r["base"], o["y"]
    # Robustness to a different registration is evaluated with a no-structural-change target.
    bad = (
        r["mode"] in PRESERVE
        or y["falseAdd"]
        or y["falseCut"]
        or y["iou"] + 1e-6 < b["iou"]
        or y["gap"] > b["gap"] + 0.035
    )
    fixed = not bad and y["gap"] <= 0.35 < b["gap"]
    delta = np.clip((b["gap"] - y["gap"]) / max(0.35, b["gap"]), -1, 1)
    precision = y["net"] / (abs(y["net"]) + 2 * y["loss"] + 0.04)
    value = -1 if bad else 0.36 * fixed + 0.33 * delta + 0.31 * precision
    return [float(value), float(bad)]


def vectors(rows, names):
    x = np.array(
        [[o["x"][key] for key in names] for r in rows for o in r["offers"]], dtype=np.float32
    )
    if not np.isfinite(x).all():
        raise ValueError("Non-finite geometry")
    return x


def fit(rows, names):
    x = vectors(rows, names)
    y = np.array([targets(r, o) for r in rows for o in r["offers"]])
    weights = np.array([1 / np.sqrt(len(r["offers"])) for r in rows for o in r["offers"]])
    weights *= 1 + 0.7 * (y[:, 0] > 0)
    print("Train", x.shape, int(sum(y[:, 0] > 0)))
    return [
        HistGradientBoostingRegressor(
            random_state=1283 + i,
            max_iter=88,
            max_leaf_nodes=19,
            learning_rate=0.088,
            l2_regularization=2.5,
            min_samples_leaf=15,
            early_stopping=False,
        ).fit(x, t, sample_weight=weights)
        for i, t in enumerate(y.T)
    ]


def rate(rows, names, model):
    x = vectors(rows, names)
    if not x.size:
        return
    ratings = np.stack([net.predict(x) for net in model], axis=1)
    options = [o for r in rows for o in r["offers"]]
    for o, (merit, risk) in zip(options, ratings, strict=True):
        z = o["x"]
        o.update(
            score=round(float(merit - 0.58 * max(0, risk)), 7),
            risk=round(float(np.clip(risk, 0, 1)), 7),
            visual=round(0.6 * z["gain"] + 0.4 * z["alignedGain"] - 0.038 * z["distance"], 7),
            simple=round(-z["roughChange"] - 0.09 * z["skewChange"] - 0.035 * z["distance"], 7),
        )


def family(o):
    return "frame" if o["kind"] == "frame" else "edge"


def best(row, key="score", branch=None):
    items = row["offers"]
    return max(
        (i for i, o in enumerate(items) if not branch or family(o) == branch),
        key=lambda i: items[i][key],
        default=None,
    )


def summary(rows, key, branch, threshold):
    c = dict(
        changed=0, gained=0, bad=0, roofs=0, adds=0, cuts=0, lost=0, meanIoUChange=0, cleanMoved=0
    )
    roofs = set()
    for r in rows:
        j = best(r, key, branch)
        if j is None:
            continue
        o = r["offers"][j]
        if o[key] < threshold:
            continue
        y, b = o["y"], r["base"]
        c["changed"] += 1
        c["bad"] += int(targets(r, o)[1])
        c["adds"] += int(y["falseAdd"])
        c["cuts"] += int(y["falseCut"])
        c["gained"] += int(b["gap"] > 0.35 >= y["gap"])
        c["lost"] += int(b["gap"] <= 0.35 < y["gap"])
        c["cleanMoved"] += int(r["mode"] in PRESERVE)
        c["meanIoUChange"] += y["iou"] - b["iou"]
        roofs.add(r["key"])
    c["roofs"] = len(roofs)
    c["meanIoUChange"] = round(c["meanIoUChange"] / len(rows), 7)
    return c


def calibrate(rows, branch):
    # Select on held development sites. Require at least two contributing sites and zero harms.
    results = []
    for t in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2]:
        c = summary(rows, "score", branch, t)
        results.append(dict(t=t, **c))
    safe = [r for r in results if not r["bad"] and r["roofs"] >= 2 and r["meanIoUChange"] > 0]
    # Prefer a more restrictive tied threshold. A disabled branch remains available as a draft.
    choice = max(safe, key=lambda r: (r["gained"], r["meanIoUChange"], r["t"]), default=None)
    return dict(threshold=choice["t"] if choice else 99.0, chosen=choice, grid=results)


def main():
    verify()
    for m in [coll.MANIFEST, extra.LOG]:
        confirm(read(m)["files"])
    parts = pickle.loads(coll.DATA.read_bytes())
    levels = pickle.loads(extra.DATA.read_bytes())
    train = parts["train"] + levels["train"]
    cal = parts["calibration"] + levels["calibration"]
    assert not {r["key"] for r in train} & {r["key"] for r in cal}
    names = sorted(next(o for r in train for o in r["offers"])["x"])
    net = fit(train, names)
    if not MODEL.exists():
        MODEL.write_bytes(pickle.dumps(net, protocol=5))
    before = vectors(cal, names)
    restored = pickle.loads(MODEL.read_bytes())
    for a, b in zip(net, restored, strict=True):
        np.testing.assert_array_equal(a.predict(before), b.predict(before))
    rate(cal, names, restored)
    rules = {k: calibrate(cal, k) for k in ["edge", "frame"]}
    report = {k: summary(cal, k, None, 0.0) for k in ("simple", "visual", "score")}
    print("Validation", report, flush=True)
    print({k: (v["threshold"], v["chosen"]) for k, v in rules.items()})
    seal(
        RULES,
        dict(
            files=files(__file__, MODEL, coll.MANIFEST, extra.LOG),
            columns=names,
            validation=report,
            branches=rules,
            train=len(train),
            validationCount=len(cal),
            seed=1283,
        ),
    )


if __name__ == "__main__":
    main()
