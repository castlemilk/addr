"""Fit competing full-gable and hipped/stepped end hypotheses on independent photographed roofs."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import ridge_gable_stop as wing
from . import select_ridge_stop_choice as pick

fit, old, d, core = pick.fit, pick.old, pick.d, pick.m
sha = core.parent.whole.sha


def extract(job):
    (split, row, b, marks), cache = job
    cv2.setNumThreads(1)
    im, roof, g = old.fit.field.photo_roof(d.roofs.ROLE, row)
    frame = core.parent.Frame(im, roof, g)
    rng = np.random.default_rng(old.trials.seed("ordered-stop/" + split + "/" + row["id"]))
    samples = []
    examples = []
    cached = iter(cache["samples"]) if cache is not None else None
    peek = next(cached, None) if cached is not None else None
    for lines, slot, members, truth, end, mode in fit.example_paths(frame, b, marks, rng):
        if cached is not None:
            if peek is None or (slot, end, mode) != (peek["slot"], peek["end"], peek["mode"]):
                continue
            seed = core.parent.geom.base.path(lines[slot])[end] * g
            if np.linalg.norm(seed - peek["points"][0]) > 1e-4:
                continue
            z, _ = pick.unpack(peek)
            peek = next(cached, None)
        else:
            z = core.evidence(frame, lines, slot, end, members)
            if z is None:
                continue
        h = wing.hypothesis(frame, lines, slot, end, z)
        samples.append(None if h is None else [h[0], h[1].tolist()])
        if h is None:
            continue
        j, x = h
        real = truth is not None
        if real:
            t = truth[int(np.argmax(truth @ z.outward))]
            diff = z.points[j] - t
            along = diff @ z.outward
            across = abs(core.parent.geom.normal(z.outward) @ diff)
            lands = abs(along) <= 0.43 and across <= 0.62
        else:
            lands = False
        examples.append((x, bool(lands), bool(real), mode))
    if cached is not None and (peek is not None or len(samples) != len(cache["samples"])):
        raise ValueError("Cached development samples differ from native geometry " + row["id"])
    return row["id"], samples, examples


def collect(split):
    jobs = fit.training_jobs(split)
    meta = (
        {r["id"]: r for r in old.corpus.records(d.WORK / "dev-choices.jsonl")}
        if split == "dev"
        else {}
    )
    with ProcessPoolExecutor(6 if split == "train" else 4) as workers:
        parts = list(workers.map(extract, [(j, meta.get(j[1]["id"])) for j in jobs], chunksize=3))
    if split == "dev":
        old.corpus.jsonl(
            d.WORK / "dev-wing-features.jsonl",
            [dict(id=uid, samples=rows) for uid, rows, _ in parts],
        )
        print(split, len(parts), sum(v is not None for _, rr, _ in parts for v in rr), flush=True)
        return
    rows = [r for _, _, group in parts for r in group]
    counts = Counter((mode, real, lands) for _, lands, real, mode in rows)
    hashes, sizes = {}, {}
    wing.OUT.mkdir(exist_ok=True)
    for name in ("gable", "axis"):
        selected = [r for r in rows if name == "axis" or r[2]]
        x = np.stack([r[0] for r in selected])
        y = np.array([(lands if name == "gable" else real) for _, lands, real, _ in selected])
        weights = np.array(
            [
                1.0 if mode == "native" else (0.72 if name == "gable" else 0.30)
                for _, _, _, mode in selected
            ]
        )
        if name == "gable":
            # Real short hipped ends near an eave are the most useful counterexamples.
            weights[(~y) & (x[:, 4] < 0.65)] *= 1.8
        weights *= len(weights) / weights.sum()
        h = HistGradientBoostingClassifier(
            max_iter=110,
            max_depth=4,
            max_leaf_nodes=11,
            learning_rate=0.065,
            min_samples_leaf=13,
            l2_regularization=3.0,
            early_stopping=False,
            random_state=45217,
        ).fit(x, y, sample_weight=weights)
        arr = fit.previous.prior.trees.export(h)
        if not np.allclose(
            core.parent.endpoint_score(arr, x[::3]), h.decision_function(x[::3]), atol=1e-8
        ):
            raise ValueError("Exported weights differ")
        fn = wing.OUT / (name + ".npz")
        np.savez_compressed(fn, **arr)
        hashes[name] = sha(fn)
        sizes[name] = [len(y), int(y.sum())]
    old.corpus.save(
        wing.OUT / "training.json",
        dict(
            engine=wing.feature_signature(),
            trainingProgram=sha(Path(__file__)),
            parent=sha(d.OUT / "training.json"),
            source=sha(d.WORK / "train-baseline.jsonl"),
            weights=hashes,
            samplesAndPositives=sizes,
            roofs=len(jobs),
            contributingRoofs=sum(bool(x) for _, _, x in parts),
            trialCounts={str(k): v for k, v in counts.items()},
        ),
    )
    print(split, len(jobs), sizes, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("train", "dev"))
    collect(p.parse_args().split)
