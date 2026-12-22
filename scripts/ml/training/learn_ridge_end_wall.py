"""Learn surveyed crest termination from the photo on both sides of a mapped end wall."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import ridge_end_wall as wall
from . import learn_ridge_gable_stop as fit

core, d, old = fit.core, fit.d, fit.old


def extract(job):
    (split, row, b, marks), cached = job
    cv2.setNumThreads(1)
    im, roof, g = old.fit.field.photo_roof(d.roofs.ROLE, row)
    frame = core.parent.Frame(im, roof, g)
    rng = np.random.default_rng(old.trials.seed("ordered-stop/" + split + "/" + row["id"]))
    arr = []
    cases = []
    remain = iter(cached["samples"]) if cached is not None else None
    clk = next(remain, None) if remain is not None else None
    for lines, slot, members, truth, end, mode in fit.fit.example_paths(frame, b, marks, rng):
        if remain is None:
            z = core.evidence(frame, lines, slot, end, members)
            if z is None:
                continue
        else:
            if clk is None or (slot, end, mode) != (clk["slot"], clk["end"], clk["mode"]):
                continue
            if (
                np.linalg.norm(core.parent.geom.base.path(lines[slot])[end] * g - clk["points"][0])
                > 1e-4
            ):
                continue
            z, _ = fit.pick.unpack(clk)
            clk = next(remain, None)
        x = wall.features(frame, z)
        cases.append(None if x is None else x.tolist())
        if truth is None or x is None:
            continue
        target = truth[int(np.argmax(truth @ z.outward))]
        points = z.points[z.eave]
        hits = np.min(np.linalg.norm(points - target, axis=1)) <= 0.53
        arr.append((x, hits, 1.0 if mode == "native" else 0.72))
    if remain is not None and len(cases) != len(cached["samples"]):
        raise ValueError("Unmatched dev geometry")
    return row["id"], cases, arr


def run(split):
    jobs = fit.fit.training_jobs(split)
    meta = (
        {r["id"]: r for r in old.corpus.records(d.WORK / "dev-choices.jsonl")}
        if split == "dev"
        else {}
    )
    with ProcessPoolExecutor(6 if split == "train" else 4) as workers:
        parts = list(workers.map(extract, [(j, meta.get(j[1]["id"])) for j in jobs], chunksize=3))
    if split == "dev":
        old.corpus.jsonl(
            d.WORK / "dev-wall.jsonl", [dict(id=uid, samples=o) for uid, o, _ in parts]
        )
        print("dev", len(parts), flush=True)
        return
    arr = [a for _, _, rs in parts for a in rs]
    x = np.stack([a[0] for a in arr])
    y = np.array([a[1] for a in arr])
    w = np.array([a[2] for a in arr])
    w *= len(w) / w.sum()
    h = HistGradientBoostingClassifier(
        max_iter=90,
        max_depth=4,
        max_leaf_nodes=11,
        min_samples_leaf=17,
        learning_rate=0.06,
        l2_regularization=3.0,
        random_state=4783,
        early_stopping=False,
    ).fit(x, y, sample_weight=w)
    weights = fit.fit.previous.prior.trees.export(h)
    if not np.allclose(
        core.parent.endpoint_score(weights, x[::4]), h.decision_function(x[::4]), atol=1e-8
    ):
        raise ValueError("Wall weights failed replay")
    f = wall.OUT / "wall.npz"
    np.savez_compressed(f, **weights)
    old.corpus.save(
        wall.OUT / "wall.json",
        dict(
            geometry=wall.signature(),
            weights=fit.sha(f),
            model=fit.sha(Path(__file__)),
            source=fit.sha(d.WORK / "train-baseline.jsonl"),
            roofs=len(parts),
            axes=len(y),
            positive=int(y.sum()),
        ),
    )
    print(len(parts), len(y), int(y.sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("train", "dev"))
    run(p.parse_args().split)
