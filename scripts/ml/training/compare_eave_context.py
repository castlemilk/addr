"""Benefit and risk for local changes relative to alternatives on the same roof."""

import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from . import square_eave_context as extra
from . import train_eave_context as first
from .reserve_eave_context import OUT, ROOT, confirm, files, read, seal, verify

PAIR = ROOT / "compare.pkl"
RULE = OUT / "pair.json"


def matrix(r):
    x = r["x"]
    at = {key: x[:, i] for i, key in enumerate(r["names"])}
    add = (at["delta"] + at["areaDelta"]) / 2
    cut = (at["delta"] - at["areaDelta"]) / 2
    common = np.column_stack(
        [
            at[k + "Delta"]
            for k in (
                "fitsupport",
                "fitend",
                "rawsupport",
                "rawend",
                "fitother",
                "fitcover",
                "axis",
                "regular",
                "direct0joint",
                "direct1joint",
                "context0joint",
                "context1joint",
            )
        ]
    )
    if len(x) == 0:
        return np.empty((0, x.shape[1] + common.shape[1] * 3 + 4))
    spread = np.maximum(0.002, common.std(0))
    return np.column_stack(
        [
            x,
            add,
            cut,
            (cut < 0.01),
            (add < 0.01),
            (common - common.mean(0)) / spread,
            (common - common.max(0)) / spread,
            common / np.maximum(0.08, at["delta"][:, None] / at["area"][:, None] ** 0.5),
        ]
    ).astype("f")


def subsets(r):
    a = {k: r["x"][:, i] for i, k in enumerate(r["names"])}
    # Never turn an enclosed courtyard into a roof. Keep all the original vertices
    # in a one-sided fill. Require the image to support a changed boundary.
    only = (a["areaDelta"] > 0) & (a["delta"] - a["areaDelta"] < 0.02)
    positive = (a["fitsupportDelta"] > 0) & (a["fitendDelta"] > 0) & (a["fitotherDelta"] < 0.04)
    return np.where(only, "fill", "reshape"), positive


def scores(net, rows):
    x = np.concatenate([matrix(r) for r in rows]).astype("f")
    reward, risks = net
    prediction = reward.predict(x) - 0.65 * risks.predict_proba(x)[:, 1]
    return np.split(prediction, np.cumsum([len(r["x"]) for r in rows])[:-1])


def fit(rows):
    x = np.concatenate([matrix(r) for r in rows])
    y = np.asarray([first.target(a, r["base"]) for r in rows for a in r["ys"]])
    good = np.asarray([first.usable(a, r["base"]) for r in rows for a in r["ys"]])
    weights = np.asarray(
        [
            (1.4 if r["mode"] in ("native", "squared") else 1.0) / np.sqrt(len(r["ys"]))
            for r in rows
            for _ in r["ys"]
        ]
    )
    options = dict(
        max_iter=110,
        max_leaf_nodes=12,
        learning_rate=0.089,
        min_samples_leaf=25,
        max_bins=90,
        early_stopping=False,
        random_state=332,
    )
    q = HistGradientBoostingRegressor(**options)
    q.fit(x, y, sample_weight=weights * (1 + 0.8 * good))
    harm = HistGradientBoostingClassifier(**options)
    harm.fit(x, ~good, sample_weight=weights)
    return q, harm


def rank(row, prob, blocked=None):
    group, visible = subsets(row)
    eligible = first.ranked(row, prob, blocked)
    valid = [j for j in eligible if visible[j]]
    return (
        valid + [j for j in eligible if not visible[j]],
        str(group[valid[0]]) if valid else "none",
    )


def calibration(net, rows):
    pairs = []
    for r, prob in zip(rows, scores(net, rows), strict=True):
        order, action = rank(r, prob)
        if action == "none":
            continue
        j = order[0]
        b = r["base"]
        z = r["ys"][j]
        pairs.append(
            dict(
                id=r["id"],
                route=first.routes(r),
                shape=action,
                score=float(prob[j]),
                acceptable=first.usable(z, b),
                passage=bool(z["gap"] <= 0.35 < b["gap"]),
                gain=z["iou"] - b["iou"],
            )
        )
    report = {}
    for route in ["straight", "fragmented"]:
        limits = {}
        accept = []
        for action in ["fill", "reshape"]:
            subset = [z for z in pairs if z["route"] == route and z["shape"] == action]
            level = max([0.0] + [z["score"] + 0.000001 for z in subset if not z["acceptable"]])
            top = [z for z in subset if z["score"] >= level]
            if len({z["id"] for z in top}) < 2:
                top = []
                level = 2.0
            limits[action] = level
            accept.extend(top)
        report[route] = dict(
            limits=limits,
            accepted=len(accept),
            roofs=len({z["id"] for z in accept}),
            gain=sum(z["gain"] for z in accept),
            passes=sum(z["passage"] for z in accept),
            errors=sum(not z["acceptable"] for z in accept),
        )
    return report


def main():
    verify()
    for f in [extra.RESULT, first.RULES]:
        confirm(read(f)["files"])
    rows = pickle.loads(first.dev.BANK.read_bytes())
    additions = pickle.loads(extra.PATH.read_bytes())
    net = fit(rows["train"] + additions["train"])
    stats = calibration(net, rows["calibration"])
    challenge = calibration(net, rows["calibration"] + additions["calibration"])
    # Compare on identical calibration cases. Any failure on the extra set
    # raises the limits before the challenger can be considered.
    orig = read(first.RULES)
    best = orig["best"].copy()
    for route, key in orig["best"].items():
        item = orig["stats"][key][route]
        c = challenge[route]
        conservative = all(
            c["limits"][shape] <= stats[route]["limits"][shape]
            or c["limits"][shape] == 2.0 == stats[route]["limits"][shape]
            for shape in c["limits"]
        )
        if conservative and (stats[route]["passes"], stats[route]["gain"]) > (
            item["passes"],
            item["gain"],
        ):
            best[route] = "paired"
    first.offer.save(PAIR, net)
    seal(
        RULE,
        dict(
            challenge=challenge,
            stats=stats,
            best=best,
            files=files(PAIR, __file__, first.RULES, extra.RESULT),
        ),
    )
    print(stats, challenge, best)


if __name__ == "__main__":
    main()
