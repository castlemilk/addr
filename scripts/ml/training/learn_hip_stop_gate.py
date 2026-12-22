"""Fit the conflict cutoff on separate roofs whose observed folds meet before the wall."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import ridge_hip_junction as hip
from . import learn_ridge_stop_choice as fit

rules = np.arange(0.24, 0.77, 0.04)
d, core, old = fit.data, fit.model, fit.old


def extract(job):
    split, row, b, marks = job
    cv2.setNumThreads(1)
    image, shell, g = old.fit.field.photo_roof(d.roofs.ROLE, row)
    frame = core.parent.Frame(image, shell, g)
    rng = np.random.default_rng(old.trials.seed("ordered-stop/" + split + "/" + row["id"]))
    rows = []
    for lines, slot, _members, truth, side, mode in fit.example_paths(frame, b, marks, rng):
        if truth is None:
            continue
        joints = hip.crossing(lines, slot, side, g)
        if not joints:
            continue
        p = core.parent.geom.base.path(lines[slot]) * g
        u = core.parent.unit(p[side] - p[1 - side])
        stop = (truth - p[side]) @ u
        station = stop.max()
        for t, _, strength, _, _ in joints:
            if t < -0.65:
                continue
            # A through-crest must continue clearly past this fold intersection.
            # Downweight the survey uncertainty band at a fold junction.
            if abs(station - t - 0.50) < 0.15:
                continue
            rows.append((strength, station <= t + 0.50, 1.0 if mode == "native" else 0.5))
    return rows


def measure(rows):
    score, protect, weight = map(np.array, zip(*rows, strict=True))
    return [
        dict(
            cut=float(cut),
            caught=float(weight[protect & (score >= cut)].sum()),
            missed=float(weight[protect & (score < cut)].sum()),
            interrupted=float(weight[(~protect) & (score >= cut)].sum()),
        )
        for cut in rules
    ]


def main():
    all_metrics = {}
    for group in ("train", "dev"):
        with ProcessPoolExecutor(4) as workers:
            parts = list(workers.map(extract, fit.training_jobs(group), chunksize=4))
        rows = [r for roof in parts for r in roof]
        all_metrics[group] = dict(
            trials=len(rows), roofs=sum(bool(v) for v in parts), settings=measure(rows)
        )
    # Physical overrun costs three times a missed extension for this conflict.
    # Take the most conservative near-optimal training setting consistent with
    # separate development measurements.
    costs = {}
    for k, v in all_metrics.items():
        costs[k] = np.array([3 * r["missed"] + r["interrupted"] for r in v["settings"]])
    eligible = (costs["train"] <= costs["train"].min() + 0.04 * max(1, costs["train"].min())) & (
        costs["dev"] <= costs["dev"].min() + 0.12 * max(1, costs["dev"].min())
    )
    idx = np.flatnonzero(eligible)
    cut = float(
        rules[idx[0]]
        if len(idx)
        else rules[
            np.argmin(
                costs["train"] / max(1, costs["train"].mean())
                + costs["dev"] / max(1, costs["dev"].mean())
            )
        ]
    )
    old.corpus.save(
        d.OUT / "wing" / "hip-junctions.json",
        dict(
            cut=cut,
            sets=all_metrics,
            geometry=hip.signature(),
            program=core.parent.whole.sha(Path(__file__)),
            parent=core.parent.whole.sha(d.OUT / "wing" / "fragment-selection.json"),
        ),
    )
    print(cut, [(k, v["trials"]) for k, v in all_metrics.items()], flush=True)


if __name__ == "__main__":
    main()
