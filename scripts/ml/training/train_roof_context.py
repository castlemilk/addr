"""Fit a scorer on outputs of the actual detector. Clipped ground-truth rings are never supplied."""

import pickle

import numpy as np
from shapely import Polygon
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_context as geom
from . import features_roof_context as features
from .reserve_roof_context import BASE, OLD, OUT, ROOT, WORK, digest, parent, read, seal
from .windows_roof_context import WINDOWS

MODEL = ROOT / "whole.pkl"
RULES = OUT / "fit.json"
DATA = WORK / "fit-assembly.json"


def labels(p, q, y, g):
    original = geom.iou(p, y)
    delta = geom.iou(q, y) - original
    ext = q - p
    cut = p - q
    leak = (ext - y).area
    lost = cut.intersection(y).area
    failed = ext.area * g * g > 0.01 and leak > 0.35 * ext.area
    badcut = cut.area * g * g > 0.01 and lost > 0.35 * cut.area
    return (
        delta,
        (leak + lost) / y.area,
        float(failed),
        float(badcut),
        float(y.hausdorff_distance(p) - y.hausdorff_distance(q)) * g,
    )


def data():
    db = read(DATA)
    if (
        db["model"] != digest(geom.__file__)
        or db["queries"] != digest(WINDOWS)
        or db["features"] != digest(features.__file__)
    ):
        raise ValueError("Rebuild features")
    targets = {r["id"]: r for k in ("train", "calibration") for r in parent.development(k)}
    batch = {}
    for r in db["rows"]:
        scene = targets[r["id"]]
        if r["role"] != scene["role"] or r["sha"] != scene["sha"]:
            raise ValueError(r["id"])
        opts = r["options"]
        if not opts:
            continue
        p = Polygon(*opts[0]["shape"])
        y = Polygon(*scene["full"])
        a = [labels(p, Polygon(*o["shape"]), y, r["g"]) for o in opts]
        batch[r["id"]] = dict(
            role=r["role"], src=scene["src"], options=opts, targets=a, initial=geom.iou(p, y)
        )
    return batch


def predict(net, options):
    x = [z["x"] for z in options]
    score = net.predict(x)
    # Above-zero means the expected increase in overlap outweighs the area risk.
    benefit = score[:, 0] - 0.65 * score[:, 1]
    benefit[0] = 0
    return benefit, score


def assess(options, margin, yhat, threshold):
    """Only append where both crops confirm cover at this location. Guard against moving the whole footprint."""
    result = []
    for i, z in enumerate(options):
        if not i:
            result.append("starting outline")
            continue
        x = z["x"]
        reason = ""
        if margin[i] < threshold:
            reason = "low expected gain"
        elif x[29] > 0.008 and x[30] > 0.008:
            reason = "moves both sides"
        elif x[30] > 0.04:
            reason = "large cut"
        elif yhat[i][2] > 0.24 or yhat[i][3] > 0.24:
            reason = "area risk"
        elif x[29] > 0.006 and min(x[34], x[39]) < 0.72:
            reason = "one view only"
        elif x[29] > 0.006 and x[23] > 0.5 and x[34] < 0.90:
            reason = "competing roof"
        result.append(reason)
    return result


def selection(net, options, t):
    margin, prediction = predict(net, options)
    reasons = assess(options, margin, prediction, t)
    chosen = max([0] + [i for i, v in enumerate(reasons) if not v], key=lambda i: margin[i])
    return int(np.argmax(margin)), chosen, reasons, margin


def evaluate(batch, net, t):
    active = []
    for key, r in batch.items():
        if r["role"] != "calibration":
            continue
        raw, chosen, _, _ = selection(net, r["options"], t or 0.01)
        idx = chosen if t is not None else raw
        if idx:
            active.append((key, r["targets"][idx]))
    return dict(
        threshold=t,
        changed=len(active),
        gain=sum(v[0] for k, v in active) / 11,
        added=sum(v[2] for k, v in active),
        cut=sum(v[3] for k, v in active),
        worse=sum(v[0] < -0.001 for k, v in active),
        roofs=[k for k, v in active],
        sources=len({batch[k]["src"] for k, v in active}),
    )


def run():
    batch = data()
    x, y, w = [], [], []
    for r in batch.values():
        if r["role"] != "train":
            continue
        for j, (z, a) in enumerate(zip(r["options"], r["targets"], strict=True)):
            if j == 0:
                continue
            x.append(z["x"])
            y.append([a[0], a[1], a[2], a[3]])
            w.append((1 + min(4, 10 * abs(a[0]))) / len(r["options"]))
    net = ExtraTreesRegressor(
        n_estimators=224, max_features=0.57, min_samples_leaf=4, random_state=221226, n_jobs=2
    )
    # Give large changes more weight, with the influence of each roof normalised by proposal count.
    net.fit(x, y, sample_weight=w)
    net.n_jobs = 1
    sweep = [
        evaluate(batch, net, t)
        for t in [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 1.1]
    ]
    safe = max(
        (v for v in sweep if not (v["worse"] or v["cut"] or v["added"])),
        key=lambda z: (z["gain"], z["threshold"]),
    )
    raw = evaluate(batch, net, None)
    print(len(x), "alternatives", raw, "selected", safe)
    ROOT.mkdir(exist_ok=True, parents=True)
    if not MODEL.exists():
        MODEL.write_bytes(pickle.dumps(net, protocol=5))
    if RULES.exists() and digest(MODEL) != read(RULES)["files"][str(MODEL)]:
        raise ValueError("Modified weights")
    if not np.allclose(
        net.predict(x), pickle.loads(MODEL.read_bytes()).predict(x), rtol=0, atol=1.0e-11
    ):
        raise ValueError("Reload")
    seal(
        RULES,
        dict(
            fit=sum(v["role"] == "train" for v in batch.values()),
            missing=[r["id"] for r in read(DATA)["rows"] if not r["options"]],
            examples=len(x),
            seed=221226,
            raw=raw,
            selected=safe,
            sweep=sweep,
            files={
                str(k): digest(k)
                for k in [
                    DATA,
                    __file__,
                    features.__file__,
                    geom.__file__,
                    MODEL,
                    BASE / "levels.json",
                    OLD / "annotations.json",
                    WINDOWS,
                ]
            },
        ),
    )


def reload():
    info = read(RULES)
    for key, expected in info["files"].items():
        if digest(key) != expected:
            raise ValueError("Drift " + key)
    return pickle.loads(MODEL.read_bytes()), info["selected"]["threshold"]


if __name__ == "__main__":
    run()
