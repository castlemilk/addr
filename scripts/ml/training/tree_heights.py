"""Fit and test a local tree height estimate. No scene or review enters fitting.

The only supervision is historical Vicmap Tree Urban data. The resulting JSON
contains monotone percentile curves, not per-tree lookups or a trained detector.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from itertools import pairwise
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import isotonic_regression

from . import tree_height_data as data

OUT = Path("data/reviews/eyes/training/tree-heights")
METHODS = ("radius", "local-area", "local-size")
VERSION = "vicmap-crown-v2"


def prior(radius):
    """scene_extract.polygon_details, representing a point's crown by an equal-radius disk."""
    return np.round(np.clip(radius * (1.15 * math.sqrt(math.pi)), 2, 24), 1)


def context(rows, method):
    sums = np.array([r["sum_r2"] for r in rows])
    if method == "local-area":
        return sums
    if method == "local-size":
        counts = np.array([r["neighbours"] for r in rows])
        return np.sqrt(sums / np.maximum(1, counts))
    if method != "radius":
        raise ValueError("Unknown context")
    return np.zeros(len(rows))


def groups(values, fractions):
    edges = np.unique(np.quantile(values, fractions))
    index = np.searchsorted(edges, values)
    return [index == i for i in np.unique(index)]


def curve(radius, height, centre):
    # Smaller bins high up the radius distribution keep rare broad crowns visible.
    # Pool order violations separately for the three conditional percentiles.
    knots = []
    for mask in groups(
        radius, [0.04, 0.12, 0.24, 0.36, 0.49, 0.61, 0.72, 0.8, 0.86, 0.91, 0.95, 0.975]
    ):
        knots.append(
            [np.median(radius[mask]), mask.sum(), *np.quantile(height[mask], [0.1, 0.5, 0.9])]
        )
    r, n, *bands = np.array(knots).T
    if len(knots) < 4 or np.any(np.diff(r) <= 0):
        raise ValueError("Insufficient distribution of crown sizes")
    q = np.stack([isotonic_regression(b, weights=n).x for b in bands])
    return {
        "context": round(float(centre), 6),
        "radii": r.round(6).tolist(),
        "percentiles": q.round(6).tolist(),
        "samples": n.astype(int).tolist(),
    }


def fit(rows, method):
    radius = np.array([r["radius"] for r in rows])
    height = np.array([r["height"] for r in rows])
    ctx = context(rows, method)
    subsets = (
        [np.ones(len(rows), bool)] if method == "radius" else groups(ctx, [0.2, 0.4, 0.6, 0.8])
    )
    curves = [curve(radius[m], height[m], np.median(ctx[m])) for m in subsets]
    if any(b["context"] <= a["context"] for a, b in pairwise(curves)):
        raise ValueError("Cannot separate local canopy contexts")
    return {
        "version": VERSION,
        "method": method,
        "curves": curves,
        "range": np.quantile(radius, [0.005, 0.995]).round(6).tolist(),
        "annulus": [data.INNER_M, data.OUTER_M],
        "mapScale": {"method": "other-crown-median", "minOthers": 5},
        "supervision": "Vicmap Tree Urban historical height estimates",
        "source": {**data.META},
        "heightVerified": False,
    }


def predict(model, rows):
    """Interpolate in radius then in context. Null intervals indicate prior fallback."""
    radius = np.array([r["radius"] for r in rows])
    ctx = context(rows, model["method"])
    curves = model["curves"]
    centres = np.array([c["context"] for c in curves])
    if len(centres) == 1:
        weights = [np.ones(len(rows))]
    else:
        weights = [np.interp(ctx, centres, w) for w in np.eye(len(centres))]
    lo, mid, hi = sum(
        np.stack([np.interp(radius, c["radii"], b) for b in c["percentiles"]]) * weight
        for c, weight in zip(curves, weights, strict=True)
    )
    low, high = model["range"]
    known = (low <= radius) & (radius <= high)
    mid = np.floor(10 * np.clip(mid, 2.0, 24.0) + 0.5) / 10
    return (
        np.where(known, mid, prior(radius)),
        np.where(known, lo, np.nan),
        np.where(known, hi, np.nan),
    )


def metrics(estimate, target):
    error = estimate - target
    return {
        "mae": float(np.mean(abs(error))),
        "bias": float(error.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "p90": float(np.quantile(abs(error), 0.9)),
    }


def paired(cells, error_before, error_after):
    """Resample entire cells with replacement, keeping each pair together."""
    ids, index, n = np.unique(cells, return_inverse=True, return_counts=True)
    if len(ids) < 2:
        return None
    delta = np.bincount(index, weights=error_before - error_after)
    draws = np.random.default_rng(29790).integers(len(ids), size=(4000, len(ids)))
    gain = delta[draws].sum(axis=1) / n[draws].sum(axis=1)
    return np.quantile(gain, [0.025, 0.975]).tolist()


def compare(rows, baseline, estimate, lo, hi):
    y = np.array([r["height"] for r in rows])
    cells = np.array([r["cell"] for r in rows])
    valid = np.isfinite(lo) & np.isfinite(hi)
    before, after = metrics(baseline, y), metrics(estimate, y)
    gain = before["mae"] - after["mae"]
    interval = paired(cells, abs(baseline - y), abs(estimate - y))
    return {
        "n": len(rows),
        "cells": len(set(cells)),
        "estimated": int(valid.sum()),
        "prior": before,
        "model": after,
        "maeGainM": gain,
        "maeGainPercent": gain * 100 / before["mae"] if before["mae"] else None,
        "paired95": interval,
        "central80Coverage": float(np.mean((lo[valid] <= y[valid]) & (y[valid] <= hi[valid])))
        if valid.any()
        else None,
        "central80WidthM": float(np.mean(hi[valid] - lo[valid])) if valid.any() else None,
        "improved": bool(
            len(set(cells)) >= 10 and interval and interval[0] > 0 and after["p90"] <= before["p90"]
        ),
    }


def score(model, rows):
    baseline = prior(np.array([r["radius"] for r in rows]))
    return compare(rows, baseline, *predict(model, rows))


def select(train, validation):
    alternatives = {name: fit(train, name) for name in METHODS}
    scores = {k: score(m, validation) for k, m in alternatives.items()}
    # Neighbourhood data is an extra dependency. Prefer the size-only curve
    # unless a context model reduces validation MAE by at least half a percent.
    selected = min(METHODS, key=lambda name: scores[name]["model"]["mae"])
    if scores[selected]["model"]["mae"] >= 0.995 * scores["radius"]["model"]["mae"]:
        selected = "radius"
    return alternatives[selected], scores


def breakdown(model, rows):
    result = {"overall": score(model, rows)}
    for label, low, high in [("small", 0, 2.5), ("medium", 2.5, 5), ("large", 5, math.inf)]:
        subset = [r for r in rows if low <= r["radius"] < high]
        if subset:
            result[label] = score(model, subset)
    return result


def train(directory, corpus):
    train_rows = data.part(directory, corpus, "train")
    validation = data.part(directory, corpus, "validation")
    chosen, scores = select(train_rows, validation)
    chosen.update(
        trainingCount=len(train_rows),
        trainSha256=corpus["splits"]["train"]["sha256"],
        sourceSha256=corpus["sourceSha256"],
        bounds=corpus["provenance"]["bounds"],
    )
    chosen["source"]["attribution"] = corpus["provenance"]["attribution"]
    # No test or transfer observations are read by model fitting or selection.
    path = directory / "model.json"
    with path.open("xb") as model:
        model.write(data.encode(chosen))
    print("Frozen", chosen["method"], data.sha(path), flush=True)
    return {"validation": scores, "selected": chosen["method"], "modelSha256": data.sha(path)}


def evaluate(directory, corpus, selection):
    path = directory / "model.json"
    if data.sha(path) != selection["modelSha256"]:
        raise ValueError("Model changed after validation")
    model = json.loads(path.read_bytes())
    for key in ("test", "transfer", "east"):
        rows = data.part(directory, corpus, key)
        selection[key] = breakdown(model, rows)
        print(key, json.dumps(selection[key]["overall"]), flush=True)
    selection["status"] = "reference-only"
    (directory / "report.json").write_bytes(data.encode(selection))


def run(source, root):
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        directory = Path(temp)
        corpus = data.export_corpus(source, directory)
        result = train(directory, corpus)
        result.update(
            {
                "version": VERSION,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "code": {
                    p.name: data.sha(p)
                    for p in (
                        Path(__file__),
                        Path(data.__file__),
                        Path(__file__).parents[1] / "scene_split.py",
                        Path(__file__).parents[1] / "tiles.py",
                        Path("scripts/import-map-tree-heights.mjs"),
                    )
                },
                "corpusSha256": data.sha(directory / "corpus.json"),
            }
        )
        evaluate(directory, corpus, result)
        dest = data.publish(directory, root)
    print(result["status"], dest)
    return dest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=data.SOURCE)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    run(args.source, args.out)
