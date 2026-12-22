"""Fit the absolute route/endpoint score and select a higher-recall operating point on calibration roofs."""

import argparse
from itertools import product

import numpy as np
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import valley_edge_coverage as model
from ..scene_training import atomic_json
from . import fit_valley_edge_routes as fit
from . import valley_edge_confirmation as reserved
from .train_fold_retrace import save_arrays
from .train_valley_branches import export

OUT = reserved.OUT


def train():
    rows, x, _ = fit.read("train")
    ys, ws = [], []
    for r in rows:
        q = r["options"]
        rate = fit.agreement(
            r["truth"], np.array([p["points"] for p in q]).reshape(-1, 2, 2) * r["gm"]
        )
        val = rate.max(0, initial=0)
        ys.append(np.column_stack([val > 0, val >= 0.90]))
        # Twenty nearly identical proposals for one physical branch do not constitute
        # twenty independent positive examples. Balance each survey mark within its roof.
        ww = np.full(len(q), 1 / max(1, len(q) / 65) ** 0.45)
        if len(rate):
            target = rate.argmax(0)
            for j in range(len(rate)):
                positive = (target == j) & (val > 0)
                ww[positive] *= 1 / max(1, positive.sum() / 3) ** 0.6
        ws.append(ww)
    y, w = np.concatenate(ys), np.concatenate(ws)
    weights = {}
    for j, key in enumerate(("valley", "span")):
        pos = y[:, j]
        balance = np.sqrt(w[~pos].sum() / max(1, w[pos].sum()))
        weights_ = w * np.where(pos, balance, 1)
        # Mine high-scoring false candidates once, from training roofs only.
        for hard_pass in (False, True):
            clf = HistGradientBoostingClassifier(
                max_iter=80 if not hard_pass else 115,
                max_leaf_nodes=15,
                max_depth=5,
                min_samples_leaf=30,
                learning_rate=0.075,
                l2_regularization=8,
                early_stopping=False,
                random_state=3651 + j,
            )
            with threadpool_limits(limits=3):
                clf.fit(x, pos, sample_weight=weights_)
                if not hard_pass:
                    prob = clf.predict_proba(x)[:, 1]
                    # A high-ranked ridge or shadow is more instructive than a clearly implausible pair.
                    weights_ = weights_ * np.where(pos, 1, 1 + 3 * prob)
                else:
                    head = export(clf)
                    assert np.allclose(
                        clf.predict_proba(x[::127])[:, 1],
                        model.first.probabilities(x[::127], head),
                        atol=1e-6,
                    )
        weights.update({key + "_" + k: v for k, v in head.items()})
    save_arrays(model.WEIGHTS, **weights)
    atomic_json(
        OUT / "route-fit.json",
        dict(
            roofs=len(rows),
            options=len(x),
            matchedOptions=int(y[:, 0].sum()),
            fullOptions=int(y[:, 1].sum()),
            weights=model.first.digest(model.WEIGHTS),
            trainInputs=model.first.digest(fit.data.OUT / "training-inputs.json"),
        ),
    )


def calibrate():
    rows, x, _ = fit.read("validation")
    chips, images = fit.data.read("validation")
    with np.load(model.WEIGHTS) as f:
        s = model.scores(x, dict(f))
    blocks = np.split(s, np.cumsum([len(r["options"]) for r in rows])[:-1])
    for i, (chip, r, source) in enumerate(zip(chips, rows, images, strict=True)):
        if r["id"] != source["id"]:
            raise ValueError("Wrong reference image")
        r["options"], blocks[i] = model.first.reviewed_scores(
            chip,
            r["options"],
            r["gm"],
            blocks[i],
            source["lines"],
            Polygon(source["ring"], source["holes"]),
        )
    old = [fit.grades(r, ()) for r in rows]
    cache = {}
    trials = []
    for a, b, paired in product(
        (0.29, 0.34, 0.39, 0.43, 0.46, 0.49, 0.52, 0.55, 0.60, 0.70),
        (0.35, 0.45, 0.55, 0.70, 1.01),
        (0, 0.07),
    ):
        rule = dict(add=a, replace=b, paired=a - paired, limit=2, anchored=False)
        per = {}
        for k, (r, ss) in enumerate(zip(rows, blocks, strict=True)):
            ix = np.flatnonzero(ss >= min(a - paired, b))
            inds = model.first.choose([r["options"][i] for i in ix], ss[ix], rule, r["gm"])
            ids = tuple(sorted(int(ix[i]) for i in inds))
            if not ids:
                continue
            if (k, ids) not in cache:
                cache[k, ids] = fit.metric.delta(old[k], fit.grades(r, ids))
            per.setdefault(r["tile"], np.zeros(7))
            per[r["tile"]] += cache[k, ids]
        delta = sum(per.values(), np.zeros(7))
        h, fp, full, ends, length, extra, lost = delta
        # Prioritise real additional branches and complete lines for the coverage trial.
        # Compare policies at increasing false-line budgets, measured per recovered reference.
        valid = (
            h > 0
            and full >= 0
            and length > 0
            and all(v[0] >= 0 and v[2] >= 0 for v in per.values())
        )
        trials.append(
            dict(
                rule=rule,
                delta=delta.tolist(),
                tiles={k: v.tolist() for k, v in per.items()},
                valid=bool(valid),
                utility=float(
                    3 * h + 1.5 * full + 0.22 * length - 0.6 * fp - 0.095 * extra - 3 * lost
                ),
            )
        )
    candidates = [t for t in trials if t["valid"] and t["delta"][2] > 0 and t["delta"][0] >= 2]
    if not candidates:
        candidates = [t for t in trials if t["valid"]]
    if not candidates:
        raise ValueError("No calibration policy recovered a valley")
    budget = next(
        k
        for k in (1, 2, 3, 5, 10, 1000)
        if any(t["delta"][1] <= k * t["delta"][0] for t in candidates)
    )
    best = max(
        (t for t in candidates if t["delta"][1] <= budget * t["delta"][0]),
        key=lambda t: (t["utility"], -t["delta"][1], t["rule"]["add"] + t["rule"]["replace"]),
    )
    card = dict(
        version=model.VERSION,
        code=model.first.digest(model.__file__),
        weights=model.first.digest(model.WEIGHTS),
        previous=model.first.digest(model.first.CARD),
        rules=best["rule"],
    )
    atomic_json(model.CARD, card)
    atomic_json(
        OUT / "training.json",
        dict(
            calibration=best,
            calibrationRoofs=len(rows),
            falseBudgetPerRecovery=budget,
            allTrials=trials,
            checkpoint=model.first.digest(model.CARD),
            classifier=model.first.digest(OUT / "route-fit.json"),
            firstBenchmark=model.first.digest(fit.data.OUT / "drawing-seal.json"),
        ),
    )
    print(best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "calibrate"))
    a = p.parse_args()
    if (OUT / "drawing-seal.json").exists():
        raise ValueError("Trial already frozen")
    if a.stage == "fit":
        train()
    calibrate()
