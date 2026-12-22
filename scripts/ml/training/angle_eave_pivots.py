"""A separate two-end estimator. Only straight, fixed-topology moves can enter."""

import pickle

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from . import select_eave_pivots as general
from .reserve_eave_pivots import OUT, ROOT, confirm, files, read, seal

MODEL = ROOT / "tilt.pkl"
RULE = OUT / "tilt.json"


def restrict(opts):
    return [dict(o, idx=i) for i, o in enumerate(opts) if o["kind"] in ("joint", "pivot")]


def signal(o):
    a = o["x"]
    v = [a[k] for k in sorted(a) if k not in ("ring", "agreement", "isPivot", "isMeet", "delta")]
    for i in (3, 4, 6, 8, 9, 10, 11):
        x = a[f"old{i}"]
        y = a[f"new{i}"]
        v.extend([(y - x) / (0.03 + abs(x)), (y - x) * a["distance"], (y - x) * a["gain3"]])
    return v + [float(o["kind"] == "joint")]


def train(rows):
    x, y, w = [], [], []
    for r in rows:
        for o in r["offers"]:
            z = general.label(r, o)
            good = z[0]
            hit = z[1]
            danger = z[2]
            y.append([hit, good, danger, z[3]])
            x.append(signal(o))
            w.append((1 + 3 * good + 5 * hit) / np.sqrt(len(r["offers"])))
    print(len(x), "examples", sum(r[0] for r in y), "passing proposals")
    net = ExtraTreesRegressor(
        random_state=726,
        max_depth=20,
        n_estimators=96,
        min_samples_leaf=3,
        max_features=0.48,
        n_jobs=2,
    )
    return net.fit(np.asarray(x, dtype="f"), y, sample_weight=w)


def rank(rows, net):
    opts = [o for r in rows for o in r["offers"]]
    y = net.predict(np.asarray([signal(o) for o in opts], dtype="f"))
    for o, (hit, good, risk, area) in zip(opts, y, strict=True):
        o["score"] = float(0.55 * hit + 0.35 * good + 0.10 * area - 0.85 * risk)
        o["risk"] = float(risk)


def choose(r):
    j = general.best(r)
    if j is None:
        return None
    x = r["offers"][j]["x"]
    # Require stronger eave evidence, undistorted fixed corners and a reduction in bend.
    if x["gain3"] <= 0 or x["gain11"] >= 0 or x["new11"] > 0.20 or x["old11"] < 0.07:
        return None
    return j


def main():
    confirm(read(general.collect.LOG)["files"])
    data = pickle.loads(general.collect.DATA.read_bytes())
    for part in data.values():
        for r in part:
            r["offers"] = restrict(r["offers"])
    net = train(data["train"])
    if not MODEL.exists():
        MODEL.write_bytes(pickle.dumps(net, protocol=5))
    val = data["validation"]
    rank(val, net)
    old = [o["score"] for r in val for o in r["offers"]]
    rank(val, pickle.loads(MODEL.read_bytes()))
    np.testing.assert_allclose(old, [o["score"] for r in val for o in r["offers"]], atol=1e-9)
    allowed = [r for r in val if choose(r) is not None]
    calibration = general.calibrate(allowed, "score")
    wins = [
        r["key"]
        for r in allowed
        if r["offers"][choose(r)]["score"] >= calibration["rule"]["threshold"]
    ]
    # A single site cannot establish operating confidence.
    accept = len(set(wins)) >= 3
    seal(
        RULE,
        dict(
            files=files(__file__, general.RULES, general.collect.LOG, MODEL, OUT / "tilt.md"),
            calibration=calibration,
            sites=sorted(set(wins)),
            accept=accept,
            open=general.assessment(val, -2),
        ),
    )
    print("Calibration", calibration["rule"], len(set(wins)), accept)


if __name__ == "__main__":
    main()
