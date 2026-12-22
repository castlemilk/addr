"""Fit v11 wing ridge weights on training geography, then select operating points on validation only."""

import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .. import roof_ridge_spans as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from .edit_crest_weights import proximity, write_atomic_npz
from .evaluate_roof_crests import marks, metric_coords, read
from .prepare_direct_valleys import digest
from .prepare_roof_crests import jobs, roof_cases

WORK = Path(".run/roof-ridge-endpoints-v11")
REPORT = Path("docs/mooroolbark-residential/ridge-endpoints-v11")
CUTOFFS = np.r_[np.arange(0.05, 1, 0.025), 1.0].round(4)
AUTO_LIMIT, REVIEW_LIMIT = 3, 3


def parent_engine():
    return model.parent.deployed(model.parent.REGISTRATION.read_bytes())[0]


def collect(job):
    cv2.setNumThreads(1)
    engine = parent_engine()
    xx, yy, masses, ids = [], [], [], []
    for uid, photo, roof, g, truth, _, classify in roof_cases(job):
        # Fixed ID subsample independent of roof type or detector outcome.
        if int.from_bytes(hashlib.sha256(str(uid).encode()).digest()[:4], "big") % 2:
            continue
        ids.append(str(uid))
        base = model.parent.predict(photo, roof, g)
        bank = model.evidence(photo, roof, g, engine, base)
        if bank is None:
            continue
        lines, x = bank
        strict = proximity(lines, truth["ridge"], g)
        if classify is None:
            y = strict.astype(int)
        else:
            classes = classify(lines)
            # Where a laser transect is indeterminate, a matching previously verified mark still counts.
            y = np.where(strict, 1, np.where((classes >= 0) & (classes != 1), 0, -1))
        known = y >= 0
        if not known.any():
            continue
        xx.append(x[known])
        yy.append(y[known])
        masses.append(np.full(known.sum(), 1 / np.sqrt(known.sum())))
    folder = WORK / "train"
    folder.mkdir(parents=True, exist_ok=True)
    x = np.concatenate(xx) if xx else np.empty((0, 28 + len(model.NATIVE)), np.float32)
    write_atomic_npz(
        folder / ("-".join(job) + ".npz"),
        dict(
            x=x,
            y=np.concatenate(yy) if yy else [],
            mass=np.concatenate(masses) if masses else [],
            ids=ids,
        ),
    )
    return len(ids), len(x)


def train(workers):
    with ProcessPoolExecutor(workers) as pool:
        census = list(pool.map(collect, jobs("train")))
    print("Training roofs and labelled spans", np.sum(census, axis=0), flush=True)
    paths = sorted((WORK / "train").glob("*.npz"))
    inputs, targets, masses = [], [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            inputs.append(z["x"])
            targets.append(z["y"])
            masses.append(z["mass"])
    x, y, mass = [np.concatenate(a) for a in (inputs, targets, masses)]
    if not len(y) or len(np.unique(y)) != 2:
        raise ValueError("Wing ridge training requires both classes")
    _, parent, _ = model.parent.deployed(model.parent.REGISTRATION.read_bytes())
    original = np.r_[parent["head"][0], np.zeros(len(model.NATIVE))]
    mean, scale = x.mean(0, dtype=np.float64), np.maximum(x.std(0, dtype=np.float64), 0.01)
    x = (x - mean) / scale
    start = original * scale
    # Each class has equal influence; bound the influence of heavily subdivided roofs.
    weight = mass * np.where(y > 0, 0.5 / mass[y == 1].sum(), 0.5 / mass[y == 0].sum())

    def objective(ab):
        a, b = ab[:-1], ab[-1]
        z = x @ a + b
        error = weight * (expit(z) - y)
        delta = a - start
        return float(weight @ (np.logaddexp(0, z) - y * z) + 0.0008 * (delta @ delta)), np.r_[
            x.T @ error + 0.0016 * delta, error.sum()
        ]

    fit = minimize(
        objective,
        np.r_[start, parent["bias"][0] + mean @ original],
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 250, "ftol": 1e-12},
    )
    if not fit.success:
        raise ValueError(fit.message)
    w = fit.x[:-1] / scale
    params = dict(weight=w.astype("f"), bias=np.float32(fit.x[-1] - mean @ w))
    write_atomic_npz(WORK / "fitted.npz", params)
    import torch

    parent_card = read(model.parent.REGISTRATION)
    pt = model.parent.REGISTRATION.with_name(parent_card["trainingFile"])
    if digest(pt) != parent_card["trainingFileSha256"]:
        raise ValueError("Parent editable weights changed")
    pack = torch.load(pt, weights_only=True, map_location="cpu")
    row = model.parent.ROWS[0]
    old = pack["state"]["head.weight"][row, :, 0, 0].clone()
    if not np.array_equal(old.numpy(), parent["head"][0]):
        raise ValueError("Editable and portable parent ridge kernels differ")
    pack["state"]["head.weight"][row, :, 0, 0].copy_(torch.from_numpy(params["weight"][:28]))
    pack["state"]["head.bias"][row].fill_(float(params["bias"]))
    pack["wingRidgeContext"] = torch.from_numpy(params["weight"][28:].copy())
    pack["wingRidgeParent"] = parent_card["checkpointSha256"]
    torch.save(pack, WORK / "fitted.pt")
    atomic_json(
        WORK / "fit.json",
        dict(
            trainingRoofs=sum(r for r, _ in census),
            positives=int(y.sum()),
            negatives=int(len(y) - y.sum()),
            trainAreas=len(paths),
            inputFeatureCount=len(w),
            changedRidgeWeights=int(np.count_nonzero(old.numpy() != w[:28].astype("f"))),
            ridgeBiasBefore=float(parent["bias"][0]),
            ridgeBiasAfter=float(params["bias"]),
            parentEditableSha256=digest(pt),
            trainingSources={p.name: digest(p) for p in paths},
        ),
    )
    print("Fitted", len(w), "coefficients from", len(y), "spans", flush=True)


def parameters(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in ("weight", "bias")}


def validate_area(job):
    cv2.setNumThreads(1)
    engine, weights = parent_engine(), parameters(WORK / "fitted.npz")
    cols = np.zeros((2, len(CUTOFFS), 3), int)
    ids = []
    for uid, photo, roof, g, truth, _, _ in roof_cases(job):
        ids.append(str(uid))
        baseline = model.parent.predict(photo, roof, g)
        ranked = model.scored(model.evidence(photo, roof, g, engine, baseline), weights)
        gt = metric_coords(truth["ridge"], g)
        added = model.extend(baseline["lines"], ranked, g, CUTOFFS[0], REVIEW_LIMIT)[
            len(baseline["lines"]) :
        ]
        probabilities = np.array([row["score"] for row in added])
        size = np.array([(probabilities >= t).sum() for t in CUTOFFS])
        for count in np.unique(size):
            # Both tiers have the same new-span cap. They differ in which older suggestions are shown.
            threshold = next(float(t) for t, n in zip(CUTOFFS, size, strict=True) if n == count)
            d = model.drawing(
                baseline,
                ranked,
                g,
                dict(
                    checkpointSha256="validation",
                    threshold=threshold,
                    reviewThreshold=threshold,
                    limit=AUTO_LIMIT,
                    reviewLimit=REVIEW_LIMIT,
                ),
            )
            for tier, result in enumerate((d, d["reviewCrests"])):
                points = marks(result["lines"], "ridge")
                hit = len(line_match_pairs(gt, metric_coords(points, g)))
                cols[tier, size == count] += np.array([len(gt), len(points), hit])
    return job, ids, cols


def publish(path, name):
    out = model.REGISTRATION.with_name(
        f"direct-roof-ridges-v11-{name}-{digest(path)[:16]}{path.suffix}"
    )
    if not out.exists():
        temp = out.with_suffix(".pending")
        temp.write_bytes(path.read_bytes())
        os.replace(temp, out)
    if digest(out) != digest(path):
        raise ValueError("Published coefficient checksum mismatch")
    return out


def calibrate(workers):
    with ProcessPoolExecutor(workers) as pool:
        areas = list(pool.map(validate_area, jobs("validation")))
    counts = sum(row[2] for row in areas)
    curves = []
    for tier, totals in enumerate(counts):
        _, old_drawn, old_hit = totals[-1]
        beta = 0.7 if tier == 0 else 2.0
        scores = (1 + beta**2) * totals[:, 2] / np.maximum(1, beta**2 * totals[:, 0] + totals[:, 1])
        n = totals[:, 1] - old_drawn
        gain = totals[:, 2] - old_hit
        # Default additions must match at least 45% of additional drawings on validation,
        # with a positive match gain and no reduction in either country's F0.7.
        allowed = np.ones(len(scores), bool)
        if tier == 0:
            allowed = (gain >= 0.45 * n) & ((gain > 0) | (n == 0))
            for bern in (True, False):
                region = sum(row[2][tier] for row in areas if row[0][1].endswith("bern") == bern)
                ratio = region[:, 2] / np.maximum(1, beta**2 * region[:, 0] + region[:, 1])
                allowed &= ratio >= ratio[-1] - 1e-12
        elif curves:
            allowed &= CUTOFFS <= curves[0]["threshold"]
        best = max(np.flatnonzero(allowed), key=lambda j: (scores[j], CUTOFFS[j]))
        curves.append(
            dict(
                threshold=float(CUTOFFS[best]),
                beta=beta,
                baseline=totals[-1].tolist(),
                selected=totals[best].tolist(),
                curve=totals.tolist(),
            )
        )
    split = set()
    for path in (WORK / "train").glob("*.npz"):
        region = "Bern" if path.stem.endswith("-bern") else "Christchurch"
        with np.load(path, allow_pickle=False) as part:
            split.update((region, str(uid)) for uid in part["ids"])
    valid = [
        (("Bern" if j[1].endswith("bern") else "Christchurch"), uid)
        for j, ids, _ in areas
        for uid in ids
    ]
    if len(set(valid)) != len(valid) or split & set(valid):
        raise ValueError("Training and validation overlap")
    atomic_json(WORK / "development-ids.json", sorted(split | set(valid)))
    card = dict(
        version="direct-roof-ridges-v11",
        parentRegistrationSha256=digest(model.parent.REGISTRATION),
        checkpointSha256=digest(WORK / "fitted.npz"),
        nativeFeatures=list(model.NATIVE),
        threshold=curves[0]["threshold"],
        reviewThreshold=curves[1]["threshold"],
        limit=AUTO_LIMIT,
        reviewLimit=REVIEW_LIMIT,
        fit=read(WORK / "fit.json"),
        validation=dict(
            roofs=len(valid), areas=[j for j, _, _ in areas], cutoffs=CUTOFFS.tolist(), tiers=curves
        ),
        inferenceSha256=digest(Path(model.__file__)),
    )
    atomic_json(WORK / "wing-operating.json", card)
    print(
        "Validation roofs",
        len(valid),
        "operating points",
        [(r["threshold"], r["baseline"], r["selected"]) for r in curves],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "calibrate"))
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    (train if a.stage == "train" else calibrate)(a.workers)
