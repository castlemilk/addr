"""Fit aerial endpoint scores and set operating thresholds on separate surveyed roofs."""

import argparse
import os
import shutil
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import valley_endpoint_choice as model
from . import bench_endpoint_choice as batch
from . import bench_roof_line_field as bench
from . import drainage_roof_samples as aerial
from .endpoint_choice_data import OUT, WORK
from .fit_roof_line_selector import targets
from .small_eave_returns import digest, read, write
from .train_stepped_roof import table
from .valley_span_metrics import measure


@lru_cache(maxsize=8)
def answers(group):
    return read(aerial.WORK / group / "answers.json")


def fitting():
    jobs = batch.fitting()
    seals = read(OUT / "ranker-features.json")["items"]
    blocks = []
    labels = []
    weights = []
    for group, row in jobs:
        uid = row["id"]
        g = row["g"]
        ref = bench.truth(row, answers(group)[uid])
        path = batch.destination("features", group, uid, "npz")
        assert digest(path) == seals[uid]
        with np.load(path) as file:
            xy = file["xy"] * g
            x = file["x"]
        if not len(xy):
            continue
        y = np.stack([targets(xy, ref[k]) for k in model.ROLES], axis=1)
        w = np.ones_like(y, dtype=float) / max(25, len(y)) ** 0.5
        for i, kind in enumerate(model.ROLES):
            truth = np.asarray(ref[kind]).reshape(-1, 2, 2)
            if len(truth):
                gap = np.minimum(
                    *(
                        np.linalg.norm(xy[:, None] - a[None], axis=-1).max(2)
                        for a in (truth, truth[:, ::-1])
                    )
                ).min(1)
                w[:, i] *= np.where(
                    y[:, i],
                    1.35 + 1.8 * np.exp(-(gap**2) / 0.55),
                    np.where(x[:, i] > 0, 2.15, 1.35),
                )
        blocks.append(x)
        labels.append(y)
        weights.append(w)
    x = np.concatenate(blocks)
    y = np.concatenate(labels)
    w = np.concatenate(weights)
    packed = {}
    for i, k in enumerate(model.ROLES):
        yi = y[:, i]
        sample = w[:, i].copy()
        for label, mass in ((True, 0.46), (False, 0.54)):
            sample[yi == label] *= mass * len(yi) / sample[yi == label].sum()
        estimator = HistGradientBoostingClassifier(
            random_state=863217,
            max_iter=155,
            max_depth=5,
            max_leaf_nodes=22,
            min_samples_leaf=35,
            learning_rate=0.07,
            l2_regularization=5,
            early_stopping=False,
        )
        estimator.fit(x, yi, sample_weight=sample)
        packed.update({k + "_" + n: v for n, v in table(estimator, x, 5).items()})
    path = WORK / "selector.npz"
    np.savez_compressed(path, **packed)
    write(
        OUT / "selector.json",
        dict(
            roofs=len(jobs),
            segments=len(y),
            positives=dict(zip(model.ROLES, y.sum(0).tolist(), strict=True)),
            selector=digest(path),
            features=digest(OUT / "ranker-features.json"),
            splits=digest(OUT / "fit-splits.json"),
        ),
    )
    print("Fitted", len(jobs), len(x), y.sum(0), flush=True)


@lru_cache(maxsize=1)
def heads():
    return model.field.segment_heads(WORK / "selector.npz", read(OUT / "selector.json")["selector"])


def get_ranked(group, row, p):
    path = batch.destination("features", group, row["id"], "npz")
    with np.load(path) as file:
        xy, x = file["xy"], file["x"]
    roof = batch.shell(read(aerial.WORK / group / "graphs" / (row["id"] + ".json")))
    return model.rank(xy, model.scores(x, heads()), roof, row["g"], p["lines"])


def metrics(ref, pred, g):
    observed = [(np.asarray(q["points"]) * g).tolist() for q in pred]
    m = measure(ref, observed)
    return np.array(
        [len(m["matches"]), m["drawn"] - len(m["matches"]), len(m["whole"]), m["coveredM"]]
    )


KEEPS = (0.0, 0.08, 0.19, 0.33, 0.48, 0.62, 0.76, 0.86, 0.94)
ADDS = (1.000001, 0.985, 0.955, 0.92, 0.88, 0.82, 0.74, 0.63, 0.50)
FLOORS = ("prior", 0.97, 0.94, 0.91, 0.86, 0.81, 0.74, 0.64, 0.52, 0.38)


def optid(q):
    return (q["kind"], tuple(sorted(tuple(np.round(p, 5)) for p in q["points"])))


def scores_for(job):
    stage, policy, group, row = job
    uid, g = row["id"], row["g"]
    ref = bench.truth(row, answers(group)[uid])
    p = batch.parent((group, row))
    ranked = get_ranked(group, row, p)
    grid = []
    cache = {}

    def score(lines, kind):
        subset = [q for q in lines if q["kind"] == kind]
        key = kind, tuple(sorted(optid(q) for q in subset))
        if key not in cache:
            cache[key] = metrics(ref[kind], subset, g)
        return cache[key]

    baseline = p["lines"] + (p["review"] if stage == "review" else [])
    base = np.array([score(baseline, k) for k in model.ROLES])
    # Cache the validated geometry once at each keep threshold. Adding in ranked order
    # makes thresholding the accepted list equivalent to rerunning with a higher floor.
    out = []
    if stage == "auto":
        lookup = {(q["kind"], model.line_key(q["points"], g)): q["score"] for q in ranked}
        for keep in KEEPS:
            kept = [
                q
                for q in p["lines"]
                if q["kind"] != "valley"
                or lookup.get(("valley", model.line_key(q["points"], g)), 1) >= keep
            ]
            for support in (101.0, 1.40, 0.80, 0.40):
                possible = [
                    q
                    for q in ranked
                    if q["kind"] == "valley"
                    and q["score"] >= min(ADDS)
                    and q["supportM"] <= support
                ]
                added = model.field.select(possible, {"valley": min(ADDS)}, g, prior=kept)
                for add in ADDS:
                    grid.append(
                        dict(
                            keep=keep,
                            add=add,
                            supportM=support,
                            review="prior",
                            priorBonus=0,
                            extension=1.000001,
                            ridgeFloor=0.0,
                        )
                    )
                    lines = kept + [q for q in added if q["score"] >= add]
                    out.append([score(lines, "valley"), base[1]])
    else:
        auto, _ = model.drawing(p["lines"], p["review"], ranked, g, policy)
        if stage == "extension":
            for th in (1.000001, 0.96, 0.90, 0.82, 0.72):
                grid.append({**policy, "extension": th})
                lines = model.extend(auto, ranked, g, th)
                out.append([score(lines, "valley"), base[1]])
        else:
            for floor in FLOORS:
                for b in (0,) if floor == "prior" else (0, 0.22):
                    for ridge in (0,) if floor == "prior" else (0, 0.96, "prior"):
                        grid.append(
                            {**policy, "review": floor, "priorBonus": b, "ridgeFloor": ridge}
                        )
                        suggestions = model.shortlist(auto, p["review"], ranked, g, floor, b, ridge)
                        out.append([score(auto + suggestions, k) for k in model.ROLES])
    return base, np.asarray(out), grid


def calibration(stage, policy):
    rows = bench.jobs(["calibrate"])
    result = bench.parallel(scores_for, [(stage, policy, g, r) for g, r in rows])
    base = sum(v[0] for v in result)
    sums = sum(v[1] for v in result)
    grid = result[0][2]

    def utility(a):
        hits, fp, full, metres = a[0] - base[0]
        rh, rf, _, _ = a[1] - base[1]
        return 4 * hits - 1.35 * fp + 0.9 * full + 0.16 * metres + 1.0 * rh - 0.45 * rf

    eligible = [
        i
        for i, x in enumerate(sums)
        if x[0, 0] >= base[0, 0]
        and x[0, 1] <= base[0, 1]
        and x[0, 3] >= base[0, 3] - 0.05
        and (stage != "review" or (x[1, 0] >= base[1, 0] - 1 and x[1, 1] <= base[1, 1] + 1))
    ]
    if eligible:
        idx = max(eligible, key=lambda i: utility(sums[i]))
    else:
        idx = 0
    chosen = grid[idx]
    write(
        OUT / ("calibration-" + stage + ".json"),
        dict(
            roofs=len(rows),
            roles=model.ROLES,
            metrics=["matched", "false", "full", "coveredM"],
            before=base.tolist(),
            after=sums[idx].tolist(),
            chosen=chosen,
            eligible=len(eligible),
            trials=[
                dict(policy=k, metrics=x.round(4).tolist()) for k, x in zip(grid, sums, strict=True)
            ],
        ),
    )
    print(stage, chosen, "before", base.tolist(), "after", sums[idx].tolist(), flush=True)
    return chosen


def freeze():
    auto = calibration("auto", {})
    extension = calibration("extension", auto)
    policy = calibration("review", extension)
    card = dict(
        version=model.VERSION,
        policy=policy,
        parent=digest(model.previous.CARD),
        engine=digest(Path(model.__file__)),
        training=digest(OUT / "training.json"),
        selectorFit=digest(OUT / "selector.json"),
        enrollment=digest(OUT / "enrollment.json"),
        development=digest(OUT / "fit-splits.json"),
    )
    for name, suffix, key in (
        ("encoder.onnx", ".onnx", "encoder"),
        ("pairs.onnx", ".pairs.onnx", "pairs"),
        ("selector.npz", ".npz", "selector"),
    ):
        src = WORK / name
        dst = model.CARD.with_suffix(suffix)
        shutil.copyfile(src, dst)
        card[key] = digest(dst)
    write(model.CARD, card)
    print("Frozen", digest(model.CARD), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "freeze"))
    {"fit": fitting, "freeze": freeze}[parser.parse_args().stage]()
    sys.stdout.flush()
    if sys.platform == "darwin":
        os._exit(0)
