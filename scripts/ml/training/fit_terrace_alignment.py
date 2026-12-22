"""Learn roof-frame corrections, then select the draw policy solely on the calibration split."""

import json
import os

import numpy as np
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .. import roof_terrace_alignment as model
from .. import roof_terrace_rims as rim
from . import (
    terrace_rim_learning as learn,
)
from . import (
    terrace_rim_selector as selector,
)
from . import (
    terrace_rim_trial as trial,
)
from .calibrate_terrace_rims import shortlisted
from .fit_local_terraces import exported
from .small_eave_returns import read, write


def outlines(part):
    if part == "train":
        with (trial.WORK / "selector-training.jsonl").open() as f:
            rows = list(map(json.loads, f))
    else:
        rows = learn.records(part)
    return {r["id"]: Polygon(r["eave"]["ring"], r["eave"]["holes"]) for r in rows}


def targets(p, ref):
    u, n, q, length = model.axes(p)
    targets = np.zeros((len(p), 3))
    if not len(ref):
        return np.zeros(len(p), bool), targets
    diff = ref[None, :, :, :] - q[:, None, :1, :]
    s = (diff * u[:, None, None, :]).sum(3)
    s.sort(axis=2)
    off = (diff * n[:, None, None, :]).sum(3)
    gap = abs(off.mean(2))
    left = s[:, :, 0]
    right = s[:, :, 1] - length[:, None]
    overlap = np.minimum(s[:, :, 1], length[:, None]) - np.maximum(0, s[:, :, 0])
    valid = (
        (abs(off[:, :, 1] - off[:, :, 0]) < 0.12 * np.maximum(0.1, s[:, :, 1] - s[:, :, 0]))
        & (gap < 1.9)
        & (abs(left) < 3.5)
        & (abs(right) < 3.5)
        & (overlap > 0.58 * np.maximum(length[:, None], s[:, :, 1] - s[:, :, 0]))
    )
    cost = np.where(valid, gap + 0.17 * (abs(left) + abs(right)), 1.0e6)
    best = cost.argmin(1)
    ix = np.arange(len(p))
    return valid.any(1), np.column_stack([off.mean(2)[ix, best], left[ix, best], right[ix, best]])


def fit():
    rows = selector.dataset("train")
    outlines_ = outlines("train")
    x = []
    t = []
    y = []
    weight = []
    for r in rows:
        p = r["p"]
        z = model.features(p, r["x"], np.array(outlines_[r["id"]].exterior.coords)[:-1] * r["g"])
        yes, target = targets(p, r["ref"])
        x.append(z)
        y.append(yes)
        t.append(target)
        weight.extend([1 / np.sqrt(len(z))] * len(z))
    x = np.vstack(x)
    y = np.concatenate(y)
    t = np.vstack(t)
    w = np.array(weight)
    w /= w.mean()
    options = dict(
        max_iter=100,
        max_leaf_nodes=13,
        min_samples_leaf=23,
        learning_rate=0.075,
        l2_regularization=7,
        early_stopping=False,
        random_state=216,
    )
    clf = HistGradientBoostingClassifier(**options).fit(
        x, y, sample_weight=w * np.where(y, 2.0, 1.0)
    )
    pack = exported(clf, "near")
    for j, key in enumerate(("lateral", "start", "end")):
        reg = HistGradientBoostingRegressor(**options, loss="absolute_error").fit(
            x[y], t[y, j], sample_weight=w[y]
        )
        pack.update(exported(reg, key))
    np.savez_compressed(trial.WORK / "alignment.npz", **pack)
    print("fitted corrections", int(y.sum()), "of", len(y), flush=True)


def grid(rows, values):
    ranks = np.full((len(rows), 14), -1.0)
    gain = np.zeros((len(rows), 15), int)
    low = np.array([r["form"][0] for r in rows])
    tiles = np.array([r["tile"].item() for r in rows])
    protect = np.array(
        [bool(r["plane"]) or (r["family"] == "pitched" and not len(r["ref"])) for r in rows]
    )
    for i, (s, n) in enumerate(values):
        ranks[i, : len(s)] = s
        gain[i, : len(n)] = n
    best = None
    for cut in np.arange(0.46, 0.951, 0.02).round(2):
        c = (ranks >= cut).sum(1)
        for minimum in (0.26, 0.45, 0.63, 0.74):
            k = np.where(low >= minimum, c, 0)
            for cap in (2, 4, 8, 14):
                a = np.minimum(cap, k)
                h = gain[np.arange(len(a)), a]
                tp = int(h.sum())
                fp = int(a.sum() - tp)
                regions = len(set(tiles[h > 0]))
                key = (tp - 1.5 * fp, tp, -fp, regions, float(cut), minimum, -cap)
                if regions < 3 or a[protect].any() or tp <= fp:
                    continue
                if best is None or key > best[0]:
                    best = (
                        key,
                        dict(
                            cut=float(cut),
                            low=minimum,
                            cap=cap,
                            correct=tp,
                            false=fp,
                            regions=regions,
                            objective=key[0],
                        ),
                    )
    return best[1] if best else None


def prepare(r, roof, w):
    p = r["p"]
    x = r["x"]
    g = r["g"]
    adjusted, near = model.adjustments(p, x, np.array(roof.exterior.coords)[:-1] * g, w)
    ok = model.inside(adjusted, roof, g)
    base = rim.evidence_scores(x, int(r["nativeWidth"]), w, "joint")
    return {**r, "p": np.where(ok[:, None, None], adjusted, p)}, near, base


def calibrate():
    edits = dict(np.load(trial.WORK / "weights.npz"))
    edits.update(dict(np.load(trial.WORK / "alignment.npz")))
    w = rim.combine_weights(edits, rim.parent.registered()[1])
    outlines_ = outlines("calibration")
    data = [prepare(r, outlines_[r["id"]], w) for r in selector.dataset("calibration")]
    ranked = []
    rows = [r for r, _, _ in data]
    for share in (0.32, 0.60, 0.82):
        for band in (0.75, 1.0):
            values = [
                shortlisted(r, near**share * base ** (1.0 - share), band) for r, near, base in data
            ]
            choice = grid(rows, values)
            if choice:
                ranked.append(dict(mode="aligned", nearShare=share, band=band, **choice))
    ranked.sort(key=lambda r: (r["objective"], r["correct"], -r["false"]), reverse=True)
    card = read(trial.WORK / "policy.json")
    original = [rule for rule in card["comparisons"] if rule["mode"] != "aligned"]
    base = max(original, key=lambda rule: (rule["objective"], rule["correct"], -rule["false"]))
    winner = bool(
        ranked
        and (ranked[0]["objective"], ranked[0]["correct"]) > (base["objective"], base["correct"])
    )
    write(trial.WORK / "alignment-calibration.json", dict(candidates=ranked, selected=winner))
    print("coordinate corrections", ranked[:3], "selected", winner, flush=True)
    if winner:
        np.savez_compressed(trial.WORK / "weights.npz", **edits)
        card["comparisons"] = [*original, *ranked]
        card["chosen"] = ranked[0]
        write(trial.WORK / "policy.json", card)


if __name__ == "__main__":
    import sys

    {"fit": fit, "calibrate": calibrate}[sys.argv[1]]()
    os._exit(0)
