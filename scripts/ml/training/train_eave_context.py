"""Calibrate change decisions without case IDs, archive scores, edit status or checker traces."""

import pickle
from collections import Counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from . import collect_eave_context as dev
from . import offer_eave_context as offer
from .reserve_eave_context import OUT, ROOT, confirm, files, read, seal, verify

MODEL = ROOT / "selection.pkl"
RULES = OUT / "rules.json"
HEADS = ["unregistered", "registered", "direct", "context"]


def usable(z, b):
    return (
        not z["falseAdd"]
        and not z["falseCut"]
        and z["gap"] <= b["gap"] + 0.02
        and z["iou"] > b["iou"]
        and z["net"] > 0.01
    )


def target(z, b):
    reduction = (b["gap"] - z["gap"]) / max(0.35, b["gap"])
    net = z["net"] / (abs(z["net"]) + 2 * z["loss"] + 0.01)
    passed = float(z["gap"] <= 0.35 < b["gap"])
    if not usable(z, b):
        return -0.6 + 0.25 * min(0.0, net) + 0.15 * max(-1.0, min(reduction, 0))
    return 0.37 * passed + 0.38 * net + 0.25 * min(1, reduction)


def matrix(r, variant):
    # Only image and shape measurements. Ablations share every option and target.
    def keep(key):
        if key.startswith(("direct", "context")):
            return key.startswith(variant)
        if variant == "unregistered" and (key.startswith("fit") or key in ("offset", "stability")):
            return False
        return True

    return r["x"][:, [keep(k) for k in r["names"]]]


def fit(data, name):
    train = data["train"]
    x = np.concatenate([matrix(r, name) for r in train])
    y = np.asarray([target(z, r["base"]) for r in train for z in r["ys"]])
    w = np.asarray([1 / np.sqrt(len(r["ys"])) for r in train for _ in r["ys"]])
    net = HistGradientBoostingRegressor(
        learning_rate=0.091,
        max_iter=115,
        max_leaf_nodes=13,
        min_samples_leaf=28,
        l2_regularization=1.2,
        max_bins=96,
        early_stopping=False,
        random_state=961,
    )
    net.fit(x, y, sample_weight=w * (1 + 0.68 * (y > 0)))
    return net


def routes(r):
    # Partition by geometry of the original, without accessing roof identity.
    if not len(r["x"]):
        return "empty"
    x = dict(zip(r["names"], r["x"][0], strict=True))
    return "fragmented" if x["complex"] >= 9 and x["rough"] > 0.21 else "straight"


def eligible(r):
    x = {k: r["x"][:, i] for i, k in enumerate(r["names"])}
    # A proposal must be local, nontrivial and in range of the development damage.
    return (
        (x["gap"] <= 2.7)
        & (x["gap"] > 0.16)
        & (x["delta"] > 0.045)
        & (x["relative"] >= -0.19)
        & (x["relative"] <= 0.6)
    )


def ranked(r, scores, blocked=None):
    keep = eligible(r)
    if blocked is not None:
        keep &= ~blocked
    return [int(i) for i in np.argsort(-scores, kind="stable") if keep[i]]


def calibrate(data, name, net):
    trials = []
    for r in data["calibration"]:
        v = net.predict(matrix(r, name))
        order = ranked(r, v)
        if not order:
            continue
        j = order[0]
        b = r["base"]
        z = r["ys"][j]
        trials.append(
            dict(
                route=routes(r),
                ok=usable(z, b),
                passage=bool(z["gap"] <= 0.35 < b["gap"]),
                roof=r["id"],
                mode=r["mode"],
                score=float(v[j]),
                gain=z["iou"] - b["iou"],
            )
        )
    bands = {}
    for route in ["fragmented", "straight"]:
        rows = [z for z in trials if z["route"] == route]
        # A higher-scoring harmful counterexample vetoes every move below it.
        t = max([0.0] + [z["score"] + 0.000001 for z in rows if not z["ok"]])
        safe = [z for z in rows if z["score"] >= t]
        if len({z["roof"] for z in safe}) < 2:
            safe = []
            t = 2.0
        bands[route] = dict(
            limit=t,
            n=len(rows),
            accepted=len(safe),
            roofs=len({z["roof"] for z in safe}),
            passes=sum(z["passage"] for z in safe),
            gain=sum(z["gain"] for z in safe),
            errors=sum(not z["ok"] for z in safe),
            modes=dict(Counter(z["mode"] for z in safe)),
        )
    return bands


def main():
    verify()
    confirm(read(dev.MANIFEST)["files"])
    data = pickle.loads(dev.BANK.read_bytes())
    assert {r["id"] for r in data["train"]}.isdisjoint(r["id"] for r in data["calibration"])
    assert all(r["names"] == data["train"][0]["names"] for split in data.values() for r in split)
    nets = {}
    rules = {}
    for name in HEADS:
        net = fit(data, name)
        nets[name] = net
        rules[name] = calibrate(data, name, net)
        print(name, rules[name])
    # Each route must earn its place on calibration. Simpler model wins ties.
    best = {
        route: max(HEADS, key=lambda k: (rules[k][route]["passes"], rules[k][route]["gain"]))
        for route in ["straight", "fragmented"]
    }
    offer.save(MODEL, nets)
    seal(
        RULES,
        dict(
            best=best,
            stats=rules,
            names=data["train"][0]["names"],
            files=files(__file__, MODEL, dev.MANIFEST),
        ),
    )
    print(best)


if __name__ == "__main__":
    main()
