"""Fit the three last biases against end-to-end one-to-one accuracy on validation roofs."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.special import logit

from .. import roof_crest_detail as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from .edit_crest_weights import WORK
from .evaluate_roof_crests import marks, metric_coords, point_distances, read
from .prepare_roof_crests import jobs, roof_cases

CUTS = np.unique(np.r_[np.arange(0.30, 0.951, 0.025), 0.975, 0.99, 0.9999]).round(5)


def area(job):
    cv2.setNumThreads(1)
    engine = model.valley.session(WORK / "encoder.onnx")
    with np.load(WORK / "edited.npz") as pack:
        weights = {k: pack[k] for k in ("head", "bias", "context")}
    totals = np.zeros((3, len(CUTS), 3), np.int64)
    for _, photo, roof, g, refs, _, _ in roof_cases(job):
        base = model.v9.predict(photo, roof, g)
        raw = model.corrections(model.evidence(photo, roof, g, engine), weights)
        for i, k in enumerate(model.KINDS):
            if refs[k] is None:
                continue
            truth = metric_coords(refs[k], g)
            selected = {kk: (raw[k] if kk == k else []) for kk in model.KINDS}
            lines, points = model.extend(
                base, selected, {kk: float(CUTS[0]) for kk in model.KINDS}, g
            )
            original = (
                base["apexes"] if k == "apex" else [r for r in base["lines"] if r["kind"] == k]
            )
            merged = points if k == "apex" else [r for r in lines if r["kind"] == k]
            additions = merged[len(original) :]
            coords = metric_coords(marks(merged, k), g)
            scores = np.asarray([r["score"] for r in additions])
            observed = {}
            for j, t in enumerate(CUTS):
                size = len(original) + int((scores >= t).sum())
                if size not in observed:
                    fn = point_distances if k == "apex" else line_match_pairs
                    observed[size] = len(fn(truth, coords[:size]))
                totals[i, j] = totals[i, j] + np.array([len(truth), size, observed[size]])
    return totals


def fit_biases(workers):
    with ProcessPoolExecutor(workers) as pool:
        total = sum(pool.map(area, jobs("validation")))
    stages = {}
    for i, k in enumerate(model.KINDS):
        rows = []
        for t, (n, p, m) in zip(CUTS, total[i], strict=True):
            rows.append(
                dict(
                    threshold=float(t),
                    marked=int(n),
                    drawn=int(p),
                    matched=int(m),
                    f1=2 * m / max(1, n + p),
                )
            )
        selected = max(rows, key=lambda r: (r["f1"], r["threshold"]))
        stages[k] = dict(selected=selected, curve=rows)
        print(k, selected, flush=True)
    atomic_json(WORK / "validation-bias.json", stages)


def write_adjusted(thresholds):
    import os

    import torch

    from .edit_crest_weights import parent, write_atomic_npz
    from .evaluate_crest_edits import arrays
    from .train_direct_valleys import state_hash

    params = arrays(WORK / "edited.npz")
    weights = torch.load(WORK / "edited.pt", weights_only=True, map_location="cpu")
    meta = read(WORK / "validation-bias.json")
    notes = {}
    for i, (k, j) in enumerate(zip(model.KINDS, model.ROWS, strict=True)):
        best = meta[k]["selected"]["threshold"]
        delta = logit(thresholds[k]) - logit(best)
        before = float(params["bias"][i])
        params["bias"][i] += delta
        weights["state"]["head.bias"][j] = float(params["bias"][i])
        notes[k] = dict(
            before=before, after=float(params["bias"][i]), delta=float(delta), equivalentCut=best
        )
    net, _ = parent()
    net.load_state_dict(weights["state"])
    pending = WORK / "balanced.tmp.pt"
    torch.save(weights, pending)
    os.replace(pending, WORK / "balanced.pt")
    write_atomic_npz(WORK / "balanced.npz", params)
    return notes, state_hash(net)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=5)
    fit_biases(p.parse_args().workers)
