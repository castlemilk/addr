"""Select operating points on separate geographic regions, with explicit simple-roof controls."""

import os

import numpy as np
from scipy.optimize import linear_sum_assignment

from .. import roof_terrace_rims as model
from . import terrace_rim_learning as data
from . import terrace_rim_trial as trial
from .small_eave_returns import write


def scoreset(row, weights, mode):
    return model.scores(row["x"], int(row["nativeWidth"]), weights, mode)


def shortlisted(row, score, band):
    indices = model.suppressed_order(row["p"], score, row["existing"], row["occupied"], band)
    base = row["existing"]
    ref = row["ref"]
    matches = data.reference_pairs(np.concatenate([base, row["p"][indices]]), ref)
    available = []
    for n in range(len(indices) + 1):
        mat = matches[: len(base) + n]
        i, j = linear_sum_assignment(mat.astype(float), maximize=True)
        available.append(int(mat[i, j].sum()))
    return score[indices], np.asarray(available) - available[0]


def grid(rows, values):
    best = None
    for cut in (
        0.32,
        0.38,
        0.44,
        0.50,
        0.55,
        0.60,
        0.64,
        0.68,
        0.72,
        0.76,
        0.80,
        0.84,
        0.88,
        0.92,
        0.95,
    ):
        for low in (0.26, 0.45, 0.63, 0.74):
            for cap in (2, 4, 8, 14):
                tp = fp = flat = pitched = 0
                regions = set()
                for r, (s, hits) in zip(rows, values, strict=True):
                    if r["form"][0] < low:
                        continue
                    n = min(cap, int((s >= cut).sum()))
                    gained = hits[n]
                    tp += gained
                    fp += n - gained
                    flat += int(r["plane"]) * n
                    pitched += int(r["family"] == "pitched" and not len(r["ref"])) * n
                    if gained:
                        regions.add(str(r["tile"]))
                if flat or pitched or tp < 3 or len(regions) < 2 or fp > tp:
                    continue
                key = (tp - 1.5 * fp, tp, -fp, len(regions), cut, low, -cap)
                if best is None or key > best[0]:
                    best = (
                        key,
                        dict(
                            cut=cut,
                            low=low,
                            cap=cap,
                            matched=int(tp),
                            extra=int(fp),
                            regions=len(regions),
                            flatFalse=flat,
                            pitchedFalse=pitched,
                        ),
                    )
    return best[1] if best and best[0][0] > 0 else None


def calibrate():
    rows = data.dataset("calibration")
    results = []
    for penalty in (25, 100):
        changes = dict(np.load(trial.WORK / f"candidate-{penalty}.npz"))
        weights = model.combine_weights(changes, model.parent.registered()[1])
        for mode in ("native", "edited"):
            for band in (0.70, 1.0):
                values = [shortlisted(r, scoreset(r, weights, mode), band) for r in rows]
                rule = grid(rows, values)
                if rule:
                    results.append(dict(penalty=penalty, mode=mode, band=band, **rule))
    write(trial.WORK / "optical-calibration.json", results)
    print("eligible", len(rows), "policies", results, flush=True)


if __name__ == "__main__":
    calibrate()
    os._exit(0)
