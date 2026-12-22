"""Train on withheld sibling arms. Calibrate on the valleys drawn on independent roofs."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .. import paired_valley_junctions as model
from . import train_valley_plane_context as parent
from .fit_roof_shapes import arrays
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import photographed, reference_pairs
from .train_intersecting_pitches import splits
from .train_wing_valley_spans import endpoint_gaps, survey_lines
from .valley_span_metrics import measure

WORK = Path(".run/drainage-junctions")
OUT = Path("docs/mooroolbark-residential/paired-valley-junctions")


def frozen_sample(part, row):
    path = WORK / part / (row["id"] + ".npz")
    if digest(path) != row["sample"]:
        raise ValueError("Photographic training sample changed on " + row["id"])
    return np.load(path, allow_pickle=False)


def initialise_runtime():
    import onnxruntime as ort

    ort.disable_telemetry_events()
    cv2.setNumThreads(1)


def observed(group, *, flags=False):
    if group == "calibration":
        with gzip.open(parent.WORK / "automatic-development.jsonl.gz", "rt") as f:
            records = list(map(json.loads, f))
    else:
        records = []
    records.extend(parent.recorded(group))
    card, weights = parent.model.registered()
    by_id = {}
    for r in records:
        if "error" in r:
            continue
        lines = np.asarray(r["lines"]).reshape(-1, 2, 2)
        removable = np.zeros(len(lines), dtype=bool)
        removable[r["indices"]] = True
        if r["indices"]:
            x = np.asarray(r["x"])
            cutoff = (
                card["quietRoofCutoff"]
                if parent.model.valley_likelihood(x[:1], weights)[0] <= card["roofSplit"]
                else card["cutoff"]
            )
            removed = np.asarray(r["indices"])[parent.model.confidence(x, weights) < cutoff]
            lines = np.delete(lines, removed, axis=0)
            removable = np.delete(removable, removed)
        by_id[r["id"]] = (lines, removable) if flags else lines
    return by_id


def positives(p, truth):
    m = reference_pairs(p, truth)
    if not len(truth):
        return np.zeros((len(p), 2))
    end = endpoint_gaps(p, truth)
    return np.column_stack([m.any(1), np.where(m, np.exp(-0.5 * (end / 0.60) ** 2), 0).max(1)])


def bank(task):
    part, row, automatic, negatives = task
    key = row["id"]
    ref = survey_lines(row, "valley")
    roof, g, _, _, views = photographed(row)
    ctx = model.JunctionImage(roof, g, views)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little"))
    p, x, labels, group = [], [], [], []

    def gather(seeds):
        offers, features, heads = model.pool(ctx, seeds, model.EMPTY)
        if not len(offers):
            return
        remaining = ref[~reference_pairs(seeds, ref).any(0)]
        y = positives(offers, remaining)
        if part == "train":
            # Sample per physical seed and keep all near-correct pairs. The other arm
            # is absent from the inputs, including its surveyed tips and incident crests.
            good = np.flatnonzero(y[:, 0] > 0)
            bad = np.flatnonzero(y[:, 0] == 0)
            hard = np.flatnonzero((endpoint_gaps(offers, remaining) < 1.7).any(1) & (y[:, 0] == 0))
            keep = np.unique(
                np.r_[
                    rng.choice(good, min(len(good), 45), replace=False),
                    rng.choice(bad, min(len(bad), 90), replace=False),
                    rng.choice(hard, min(len(hard), 30), replace=False),
                ]
            )
            offers, features, heads, y = offers[keep], features[keep], heads[keep], y[keep]
        p.append(offers)
        x.append(features)
        labels.append(y)
        group.append(heads)

    if part == "train":
        # Actual false valley calls, hard single-plane examples and real step and hip
        # seeds teach the model that an apparent V may have no second valley.
        for seed in ref:
            gather(seed[None])
            gather(seed[None] + rng.normal(0, 0.23, (1, 2, 2)))
        extra = np.concatenate([survey_lines(row, k) for k in ("terrace-step", "hip")])
        if len(extra):
            for i in rng.choice(len(extra), min(len(extra), 2), replace=False):
                gather(extra[i : i + 1])
        for path in negatives:
            gather(np.asarray(path)[None] * g)
        if len(automatic):
            gather(automatic)
    elif len(automatic):
        gather(automatic)
    name = WORK / part / (key + ".npz")
    if x:
        np.savez_compressed(
            name,
            x=np.concatenate(x),
            y=np.concatenate(labels),
            paths=np.concatenate(p),
            groups=np.concatenate(group),
            before=automatic,
            ref=ref,
        )
    return dict(
        id=key,
        tile=row["spatialGroup"],
        photo=row["image"]["sha256"],
        peer=(row.get("registeredPhoto") or {}).get("sha256"),
        views=len(views),
        candidates=sum(map(len, p)),
        eligible=sum(int(y[:, 0].sum()) for y in labels),
        sample=digest(name) if x else None,
    )


def prepare():
    data = splits()
    report = read(parent.OUT / "training-junction-pairs.json")
    hard = {}
    for r in report["samePlaneExamples"]:
        hard.setdefault(r["roof"], []).append(r["points"])
    roster = {}
    for part in ("train", "calibration"):
        obs = observed(part)
        rows = data[part]
        if part == "train":
            controls = sorted(
                rows, key=lambda r: hashlib.sha256(("pair-control" + r["id"]).encode()).digest()
            )[:160]
            selected = set(obs) | set(hard) | {r["id"] for r in controls}
            rows = [r for r in rows if r["id"] in selected or len(survey_lines(r, "valley"))]
        else:
            rows = [r for r in rows if r["id"] in obs]
        (WORK / part).mkdir(parents=True, exist_ok=True)
        tasks = [(part, r, obs.get(r["id"], model.EMPTY), hard.get(r["id"], [])) for r in rows]
        with ProcessPoolExecutor(6, initializer=initialise_runtime) as ex:
            results = []
            for i, item in enumerate(ex.map(bank, tasks, chunksize=2), 1):
                results.append(item)
                if i % 125 == 0:
                    print(part, i, flush=True)
        roster[part] = results
        print(
            part,
            len(results),
            sum(q["candidates"] for q in results),
            sum(q["eligible"] for q in results),
            flush=True,
        )
    write(WORK / "roster.json", roster)


def counts(records, cutoff, limit=None):
    result = Counter()
    for p, scores, groups, base, ref in records:
        chosen = model.select(p, scores, groups, cutoff)[:limit]
        if not chosen:
            continue
        before = measure(ref.tolist(), base.tolist())
        after = measure(ref.tolist(), np.concatenate([base, p[chosen]]).tolist())
        result["recovered"] += len(after["matches"]) - len(before["matches"])
        result["extra"] += len(chosen) - (len(after["matches"]) - len(before["matches"]))
        result["coveredM"] += after["coveredM"] - before["coveredM"]
        result["roofs"] += 1
    return {k: round(float(result[k]), 3) for k in ("recovered", "extra", "coveredM", "roofs")}


def fit():
    roster = read(WORK / "roster.json")
    train_x, train_y, weight = [], [], []
    for q in roster["train"]:
        if not q["sample"]:
            continue
        with frozen_sample("train", q) as dat:
            x, y = dat["x"], dat["y"]
            train_x.append(x)
            train_y.append(y)
            # Limit large roofs' contribution and keep rare, well-localised pairs visible.
            weight.append(np.where(y[:, 0] > 0, 7.0, 1.0) / np.sqrt(max(1, len(y) / 120)))
    forest = ExtraTreesRegressor(
        n_estimators=80,
        max_depth=15,
        min_samples_leaf=5,
        max_features=0.65,
        random_state=8172,
        n_jobs=6,
    )
    forest.fit(
        np.concatenate(train_x), np.concatenate(train_y), sample_weight=np.concatenate(weight)
    )
    head = arrays(forest)
    checkpoint = model.MODEL.with_suffix(".npz")
    np.savez_compressed(checkpoint, **head)
    development, confirmation = [], []
    for q in roster["calibration"]:
        if not q["sample"]:
            continue
        with frozen_sample("calibration", q) as d:
            row = (d["paths"], model.confidence(d["x"], head), d["groups"], d["before"], d["ref"])
            bucket = confirmation if q["tile"] in ("2665-1258", "2666-1258") else development
            bucket.append(row)
    policy = []
    for level in np.linspace(0.08, 0.88, 41):
        policy.append(dict(cutoff=round(float(level), 4), **counts(development, level)))
    # Fit both operating points on development only. Allow abstention when a false
    # completion costs more than the improvement on the hand/survey-drawn references.
    best = max(
        policy,
        key=lambda q: (q["recovered"] - 2 * q["extra"], q["coveredM"], -q["extra"], q["cutoff"]),
    )
    review_policy = [
        dict(cutoff=q["cutoff"], **counts(development, q["cutoff"], 2)) for q in policy
    ]
    review = max(review_policy, key=lambda q: (q["recovered"], -q["extra"], q["cutoff"]))
    draw_cutoff = (
        best["cutoff"] if best["recovered"] > 0 and best["recovered"] > 2 * best["extra"] else 1.01
    )
    review_cutoff = min(draw_cutoff, review["cutoff"])
    card = dict(
        version=model.MODEL.name,
        weights=digest(checkpoint),
        roster=digest(WORK / "roster.json"),
        drawCutoff=draw_cutoff,
        reviewCutoff=review_cutoff,
        development=best,
        reviewDevelopment=review,
        confirmation=counts(confirmation, draw_cutoff),
        reviewConfirmation=counts(confirmation, review_cutoff, 2),
        maxReviewPerRoof=2,
        trainingRoofs=len(roster["train"]),
        trainingRows=sum(map(len, train_y)),
        positiveRows=int(np.concatenate(train_y)[:, 0].sum()),
        calibrationRoofs=len(roster["calibration"]),
        developmentWithOffers=len(development),
        confirmationWithOffers=len(confirmation),
        seed=8172,
        trainingJunctions=digest(parent.OUT / "training-junction-pairs.json"),
    )
    write(model.MODEL.with_suffix(".json"), card)
    write(WORK / "development.json", policy)
    print(json.dumps(card, indent=2), flush=True)


if __name__ == "__main__":
    initialise_runtime()
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "fit", "both"])
    stage = parser.parse_args().stage
    if stage in ("prepare", "both"):
        prepare()
    if stage in ("fit", "both"):
        fit()
