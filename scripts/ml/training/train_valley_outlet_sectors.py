"""Fit the adjoining roof facets at each end of an existing automatic valley."""

import hashlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .. import paired_valley_junctions as model
from . import train_paired_valley_junctions as paired
from .fit_roof_shapes import arrays
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import photographed
from .train_intersecting_pitches import splits
from .train_valley_colour_spans import labels
from .train_wing_valley_spans import survey_lines
from .valley_span_metrics import measure


def sample(task):
    part, row, auto, removable, difficult = task
    roof, g, _, _, views = photographed(row)
    frame = model.JunctionImage(roof, g, views)
    refs = survey_lines(row, "valley")
    if part == "calibration":
        p = auto[removable]
    else:
        key = hashlib.sha256(("outlet/" + row["id"]).encode()).digest()[:8]
        rng = np.random.default_rng(int.from_bytes(key, "little"))
        edges = frame.seams[rng.permutation(len(frame.seams))[:12]]
        halves = refs[:, :1] + (refs[:, 1:] - refs[:, :1]) * np.array([0.25, 0.85])[None, :, None]
        p = np.concatenate(
            [
                auto,
                np.asarray(difficult).reshape(-1, 2, 2) * g,
                refs,
                halves,
                edges,
                *(refs + rng.normal(0, k, size=refs.shape) for k in (0.12, 0.28, 0.50, 0.85)),
                *(survey_lines(row, k)[:12] for k in ("ridge", "hip", "terrace-step")),
            ]
        )
        p = p[model.wings.unique(p, 0.08)]
        p = p[np.linalg.norm(p[:, 1] - p[:, 0], axis=1) >= 0.45]
    if not len(p):
        return None
    x = frame.outlet_features(p)
    y = labels(p, refs)[:, [0, 4]]
    return row["spatialGroup"], x, y, auto, removable, refs


def withdrawals(records, cut):
    recovered, lost, length, false, roofs = 0, 0, 0.0, 0, 0
    for scores, base, removable, ref, before in records:
        weak = np.flatnonzero(removable)[scores < cut]
        if not len(weak):
            continue
        after = measure(ref.tolist(), np.delete(base, weak, axis=0).tolist())
        lost += len(set(before["matches"]) - set(after["matches"]))
        recovered += len(set(after["matches"]) - set(before["matches"]))
        length += max(0, before["coveredM"] - after["coveredM"])
        false += len(weak) + len(after["matches"]) - len(before["matches"])
        roofs += 1
    return dict(
        cutoff=float(cut),
        lost=lost,
        recovered=recovered,
        lengthLostM=round(length, 4),
        falseRemoved=false,
        roofs=roofs,
    )


def train():
    rosters = read(paired.WORK / "roster.json")
    data = splits()
    hard = {}
    for r in read(paired.parent.OUT / "training-junction-pairs.json")["samePlaneExamples"]:
        hard.setdefault(r["roof"], []).append(r["points"])
    for part in ("train", "calibration"):
        auto = paired.observed(part, flags=True)
        ids = {q["id"] for q in rosters[part]}
        tasks = []
        for row in data[part]:
            if row["id"] not in ids:
                continue
            lines, flags = auto.get(row["id"], (model.EMPTY, np.array([], bool)))
            if part == "train" or flags.any():
                tasks.append((part, row, lines, flags, hard.get(row["id"], [])))
        with ProcessPoolExecutor(6, initializer=paired.initialise_runtime) as pool:
            records = [q for q in pool.map(sample, tasks, chunksize=3) if q is not None]
        if part == "train":
            x = np.concatenate([q[1] for q in records])
            y = np.concatenate([q[2] for q in records])
            forest = ExtraTreesRegressor(
                n_estimators=80,
                max_depth=14,
                min_samples_leaf=5,
                max_features=0.60,
                random_state=9184,
                n_jobs=6,
            )
            forest.fit(x, y, sample_weight=1 + 2 * np.maximum(y[:, 0], y[:, 1]))
            head = arrays(forest)
            n = len(x)
            continue
        dev, confirm = [], []
        for tile, x, _, base, flags, refs in records:
            bucket = confirm if tile in ("2665-1258", "2666-1258") else dev
            bucket.append(
                (
                    model.outlet_support(x, head),
                    base,
                    flags,
                    refs,
                    measure(refs.tolist(), base.tolist()),
                )
            )
    with np.load(model.MODEL.with_suffix(".npz")) as f:
        pack = {k: f[k] for k in f if not k.startswith("outlet_")}
    pack.update({"outlet_" + k: v for k, v in head.items()})
    target = model.MODEL.with_suffix(".npz")
    np.savez_compressed(target, **pack)
    card = read(model.MODEL.with_suffix(".json"))
    levels = np.r_[0, np.geomspace(0.001, 0.22, 48)]
    rates = [withdrawals(dev, c) for c in levels]
    safe = [q for q in rates if q["lost"] == 0 and q["lengthLostM"] == 0]
    # Choose the middle of the safe plateau. The adjoining confirmation tiles then
    # veto the change if even a partial surveyed segment loses length there.
    top = max(q["falseRemoved"] for q in safe)
    viable = [q for q in safe if q["falseRemoved"] >= 0.75 * top]
    best = viable[(len(viable) - 1) // 2]
    check = withdrawals(confirm, best["cutoff"])
    cutoff = (
        best["cutoff"]
        if top > 0
        and check["lengthLostM"] == 0
        and check["lost"] == 0
        and check["falseRemoved"] > 0
        else 0.0
    )
    card.update(
        weights=digest(target),
        outletCheck=dict(
            cutoff=cutoff,
            trainingRows=n,
            development=best,
            confirmation=check,
            calibrationDrawings=len(dev) + len(confirm),
        ),
    )
    write(model.MODEL.with_suffix(".json"), card)
    write(paired.WORK / "outlet-development.json", rates)
    print(card["outletCheck"], flush=True)


if __name__ == "__main__":
    paired.initialise_runtime()
    train()
