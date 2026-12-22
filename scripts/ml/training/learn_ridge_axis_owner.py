"""Fit physical crest ownership from original training drawings and independent surveyed axes."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import ridge_axis_owner as model
from . import learn_ridge_stop_choice as fit

d, core, old = fit.data, fit.model, fit.old


def extract(job):
    _, row, b, marks = job
    cv2.setNumThreads(1)
    im, roof, g = old.fit.field.photo_roof(d.roofs.ROLE, row)
    frame = core.parent.Frame(im, roof, g)
    data = model.fields(frame, b["lines"])
    sam = []
    for i, (x, nearby) in data.items():
        p = core.parent.geom.base.path(b["lines"][i]) * g
        ref = fit.previous.reference(p, marks, g)
        real = ref is not None
        if real:
            u = core.parent.unit(ref[1] - ref[0])
            n = core.parent.geom.normal(u)
            gap = abs((p - ref[0]) @ n).mean()
            for _, j, z in nearby:
                if z[0] < 0.77 or z[3] < 0.68:
                    continue
                q = core.parent.geom.base.path(b["lines"][j]) * g
                alt = fit.previous.reference(q, marks, g)
                if alt is None:
                    continue
                common = min(np.linalg.norm(ref - alt), np.linalg.norm(ref - alt[::-1])) < 0.05
                if common and abs((q - ref[0]) @ n).mean() + 0.20 < gap:
                    real = False
                    break
        sam.append((x, real))
    return sam


def main():
    jobs = fit.training_jobs("train")
    with ProcessPoolExecutor(6) as workers:
        parts = list(workers.map(extract, jobs, chunksize=3))
    flat = [v for r in parts for v in r]
    x = np.stack([v[0] for v in flat])
    y = np.array([v[1] for v in flat])
    h = HistGradientBoostingClassifier(
        max_iter=120,
        max_leaf_nodes=15,
        max_depth=4,
        min_samples_leaf=18,
        learning_rate=0.07,
        l2_regularization=3.0,
        early_stopping=False,
        random_state=5251,
    ).fit(x, y)
    arr = fit.previous.prior.trees.export(h)
    if not np.allclose(
        core.parent.endpoint_score(arr, x[::4]), h.decision_function(x[::4]), atol=1e-8
    ):
        raise ValueError("Physical axis export differs")
    f = model.OUT / "owner.npz"
    np.savez_compressed(f, **arr)
    old.corpus.save(
        model.OUT / "owner.json",
        dict(
            geometry=model.signature(),
            weight=core.parent.whole.sha(f),
            program=core.parent.whole.sha(Path(__file__)),
            source=core.parent.whole.sha(d.WORK / "train-baseline.jsonl"),
            roofs=len(jobs),
            drawnRidges=len(y),
            physicalOwners=int(y.sum()),
        ),
    )
    print(len(jobs), len(y), int(y.sum()), flush=True)


if __name__ == "__main__":
    main()
