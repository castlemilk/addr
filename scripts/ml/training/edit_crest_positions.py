"""Fit two coordinate weights using unique nearby summit marks on training roofs and validate the merge radius."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import roof_crest_detail as model
from ..scene_training import atomic_json
from .edit_crest_weights import WORK
from .evaluate_roof_crests import metric_coords, point_distances
from .prepare_direct_valleys import digest
from .prepare_roof_crests import jobs, roof_cases

RADII = (0, 1.0, 1.25, 1.5, 1.75, 2.0)


def cohort(task):
    split, job = task
    cv2.setNumThreads(1)
    from .evaluate_crest_edits import arrays
    from .evaluate_roof_crests import read

    engine = model.valley.session(WORK / "encoder.onnx")
    params = arrays(WORK / "balanced.npz")
    card = read(WORK / "operating.json")
    rows = []
    for ident, im, roof, g, refs, _, _ in roof_cases(job):
        if refs["apex"] is None:
            continue
        # Use a fixed half of the training roofs distributed across every survey tile.
        if split == "train" and hashlib.sha256(str(ident).encode()).digest()[0] % 2:
            continue
        base = model.v9.predict(im, roof, g)
        raw = model.corrections(model.evidence(im, roof, g, engine), params)
        _, points = model.extend(base, raw, card["thresholds"], g)
        rows.append((g, refs["apex"], base["apexes"], points))
    return split, rows


def fit(workers):
    tasks = [(s, j) for s in ("train", "validation") for j in jobs(s) if j[1].endswith("bern")]
    by = {"train": [], "validation": []}
    with ProcessPoolExecutor(workers) as pool:
        for split, rows in pool.map(cohort, tasks):
            by[split].extend(rows)
    numerator = 0.0
    denominator = 0.0
    seen = 0
    for g, truth, start, complete in by["train"]:
        if not truth:
            continue
        gt = np.asarray(truth) * g
        added = complete[len(start) :]
        for i, j in model.apex_pairs(start, added, g, 2.0):
            p = np.asarray(start[i]["point"]) * g
            q = np.asarray(added[j]["point"]) * g
            ds = np.linalg.norm(gt - p, axis=1)
            de = np.linalg.norm(gt - q, axis=1)
            neighbor = np.minimum(ds, de).argmin()
            if min(ds[neighbor], de[neighbor]) > 1.0:
                continue
            if ds.argmin() != de.argmin() and ds.min() < 0.65 and de.min() < 0.65:
                continue
            d = q - p
            # Project location error onto the visually supported displacement, with each target bounded to the segment.
            a = np.clip((gt[neighbor] - p) @ d / (d @ d), 0, 1)
            numerator += float(a * (d @ d))
            denominator += float(d @ d)
            seen += 1
    if seen < 20:
        raise ValueError("Insufficient training pairs")
    weight = numerator / denominator
    curve = []
    for radius in RADII:
        marked = drawn = matched = 0
        for g, truth, before, after in by["validation"]:
            selected = model.correct_apex_positions(before, after, g, radius, [1 - weight, weight])
            pred = metric_coords([p["point"] for p in selected], g)
            marked += len(truth)
            drawn += len(pred)
            matched += len(point_distances(metric_coords(truth, g), pred))
        curve.append(
            dict(
                radius=radius,
                marked=marked,
                drawn=drawn,
                matched=matched,
                f1=2 * matched / (marked + drawn),
            )
        )
    winner = max(curve, key=lambda v: (v["f1"], -v["radius"]))
    record = dict(
        encoderSha256=digest(WORK / "encoder.onnx"),
        sourceWeightsSha256=digest(WORK / "balanced.npz"),
        trainingRoofs=len(by["train"]),
        validationRoofs=len(by["validation"]),
        matchedTrainingPairs=seen,
        weights=[1 - weight, weight],
        radius=winner["radius"],
        validation=curve,
    )
    atomic_json(WORK / "position-edit.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    fit(parser.parse_args().workers)
