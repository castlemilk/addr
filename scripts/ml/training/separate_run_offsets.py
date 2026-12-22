"""Two inference targets. Registration can improve a photo overlay without licensing a map edit."""

import pickle

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from . import select_run_offsets as earlier
from .reserve_run_offsets import OUT, ROOT, digest, read, seal

MODEL = ROOT / "frame.pkl"
RULE = OUT / "frame.json"
PLAN = OUT / "registration.md"


def context(row, o):
    choices = row["choices"]
    a = np.array(o["offset"])
    others = np.stack([z["offset"] for z in choices if z["kind"] != "side"] or [a])
    rigid = next((np.array(z["offset"]) for z in choices if z["kind"] == "rigid"), np.zeros_like(a))
    robust = np.median(others, axis=0)
    dev = abs(robust - a)
    moving = abs(a) > 0.20
    support = (abs(others) < 0.25).mean(0)
    return earlier.features(o) + [
        float(q)
        for q in [
            abs(a - rigid).max(),
            abs(a - rigid).mean(),
            abs(rigid).max(),
            abs(robust).mean(),
            dev.mean(),
            dev.max(),
            np.median(dev),
            moving.mean(),
            np.mean(support),
            np.sum((~moving) & (support > 0.49)),
            np.mean(abs(others - a) < 0.25),
            np.mean(np.max(abs(others - a), axis=1) < 0.25),
            np.mean(np.max(abs(others), axis=1) < 0.25),
            abs(a).max() - abs(rigid).max(),
            np.sum(moving),
            np.max(abs(robust) * (~moving)),
            np.max(abs(robust) * moving),
            np.mean(np.maximum(0.0, abs(robust) - dev)),
        ]
    ]


def outcome(row, o, layer):
    a = o["target"]
    b = row["base"]
    if layer == "map" and row["mode"] == "shift":
        return [0, 0, -1, 1]
    hazard = a["falseCut"] or a["falseAdd"] or a["iou"] < b["iou"] or a["gap"] > b["gap"] + 0.08
    gain = np.clip((a["iou"] - b["iou"]) * 10, -1, 1)
    improved = a["iou"] > b["iou"] and a["gap"] <= b["gap"] + 0.04
    if layer == "photo":
        # Fit the whole visible section in its own frame. Apply opening and contact checks separately.
        hazard = a["iou"] < b["iou"] - 0.002 or a["gap"] > b["gap"] + 0.2
    return [
        int(improved and not hazard),
        int(not hazard and a["gap"] <= 0.35 < b["gap"]),
        gain,
        int(hazard),
    ]


def train(rows):
    x = []
    y = []
    ww = []
    for r in rows:
        for o in r["choices"]:
            x.append(context(r, o))
            y.append(outcome(r, o, "map") + outcome(r, o, "photo"))
            ww.append(
                (2 if r["mode"] in ("native", "intact", "shift") else 1) / len(r["choices"]) ** 0.5
            )
    model = ExtraTreesRegressor(
        n_estimators=192, min_samples_leaf=3, max_features=0.55, n_jobs=2, random_state=12229
    )
    model.fit(x, y, sample_weight=ww)
    model.n_jobs = 1
    return model


def scores(model, rows):
    feats = [context(r, o) for r in rows for o in r["choices"]]
    if not feats:
        return
    preds = iter(model.predict(feats))
    for r in rows:
        for o in r["choices"]:
            p = next(preds)
            o["map"] = float(p[:4] @ [0.48, 0.36, 0.16, -1.1])
            o["photo"] = float(p[4:] @ [0.32, 0.38, 0.30, -0.36])


def veto(r, o):
    # A common translation and a contour correction are indistinguishable without anchors.
    if o["kind"] == "rigid" or o["quality"]["motion"] > 0.35:
        return "uncertain alignment"
    a = np.array(o["offset"])
    if max(abs(a)) <= 0.35:
        return "within tolerance"
    nearby = [
        z["offset"]
        for z in r["choices"]
        if z["kind"] in ("independent", "stable", "connected", "anchor", "corners")
    ]
    if len(nearby) < 2:
        return "insufficient evidence"
    stable = (abs(a) < 0.20) & (np.mean(abs(np.asarray(nearby)) < 0.25, axis=0) > 0.49)
    if stable.sum() < 2:
        return "few fixed edges"
    if o["quality"]["effect"] <= 0 or o["quality"]["cornerGain"] < 0:
        return "weaker return"
    return ""


def decide(r, t, layer):
    choices = r["choices"]
    if not choices:
        return None, r["skip"] or "no option"
    i = max(range(len(choices)), key=lambda j: choices[j][layer])
    o = choices[i]
    block = o.get("block", "")
    if layer == "map":
        block = block or veto(r, o)
    if block:
        return None, block
    if o[layer] < t:
        return None, "low confidence"
    return i, ("residual" if layer == "map" else "view only")


def calibrate(rows, layer):
    curve = []
    for k in range(0, 105, 2):
        t = k * 0.01
        report = dict(
            threshold=t, changed=0, corrected=0, lost=0, risk=0, clean=0, native=0, gain=0.0
        )
        for r in rows:
            i, _ = decide(r, t, layer)
            if i is None:
                continue
            o = r["choices"][i]
            clean = r["mode"] == "intact" or (layer == "map" and r["mode"] == "shift")
            _, passed, _, risk = outcome(r, o, layer)
            report["changed"] += 1
            report["clean"] += int(clean)
            report["corrected"] += passed
            report["risk"] += risk
            report["native"] += int(r["mode"] == "native")
            report["lost"] += int(r["base"]["gap"] <= 0.35 < o["target"]["gap"])
            report["gain"] += o["target"]["iou"] - r["base"]["iou"]
        curve.append(report)
    safe = [x for x in curve if not (x["lost"] or x["clean"] or x["risk"])]
    chosen = max(safe, key=lambda z: (z["corrected"], z["gain"], z["threshold"]))
    return dict(rule=chosen, curve=curve)


def main():
    dev = read(earlier.DEV)
    net = train(dev["train"])
    if not MODEL.exists():
        MODEL.write_bytes(pickle.dumps(net, protocol=5))
    saved = pickle.loads(MODEL.read_bytes())
    validation = dev["calibration"]
    x = [context(r, o) for r in validation for o in r["choices"]]
    if not np.array_equal(net.predict(x), saved.predict(x)):
        raise ValueError("Reload")
    scores(saved, validation)
    report = {k: calibrate(validation, k) for k in ("map", "photo")}
    for k in report:
        print(k, report[k]["rule"], report[k]["curve"][0])
    seal(
        RULE,
        dict(
            files={str(f): digest(f) for f in (earlier.DEV, earlier.RULES, PLAN, MODEL, __file__)},
            **report,
        ),
    )


if __name__ == "__main__":
    main()
