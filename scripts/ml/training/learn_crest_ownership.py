"""Fit the final ownership check against the complete drawing on separate roof cells."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import ridge_crest_ownership as owner
from . import learn_joint_crest as joint

m = owner.base
first = joint.first
old, OUT, WORK = joint.old, joint.OUT, joint.WORK


def extract(job):
    _, r, b, marks = job
    cv2.setNumThreads(1)
    im, poly, g = old.fit.field.photo_roof(first.data.data.roofs.ROLE, r)
    f = m.core.parent.Frame(im, poly, g)
    lines = b["lines"]
    options = list(owner.proposals(f, lines))
    if not options:
        return []
    axes = m.paths(lines, g)
    refs = [(m.geom.base.path(q) * g).tolist() for q in marks]
    orig = joint.measure(refs, [q.tolist() for q in axes.values()])
    ends = first.data.prior.base.previous.test.ridge_matches(lines, marks, g)[1]
    cache = {}
    out = []
    for i, j, _, x in options:
        if j not in cache:
            res = joint.measure(refs, [q.tolist() for k, q in axes.items() if k != j])
            newends = first.data.prior.base.previous.test.ridge_matches(
                [q for k, q in enumerate(lines) if k != j], marks, g
            )[1]
            lost = len(set(orig["matches"]) - set(res["matches"]))
            over = sum(
                int(((ends[k] <= 0.50) & (newends[k] > 0.50)).sum())
                for k in ends.keys() & newends.keys()
            )
            dc = res["coveredM"] - orig["coveredM"]
            du = res["unsupportedM"] - orig["unsupportedM"]
            cache[j] = [int(lost == 0 and over == 0 and dc > -0.10), dc, du, lost, over]
        out.append((x, cache[j], i, j))
    return out


def collect(split):
    jobs = first.fit.training_jobs(split)
    with ProcessPoolExecutor(6) as pool:
        parts = list(pool.map(extract, jobs, chunksize=3))
    rows = [(k, *q) for k, p in enumerate(parts) for q in p]
    np.savez_compressed(
        WORK / (split + "-contained.npz"),
        x=np.stack([q[1] for q in rows]),
        y=np.array([q[2] for q in rows]),
        i=np.array([[q[0], q[3], q[4]] for q in rows]),
    )
    print(split, len(rows), flush=True)


def train():
    t = np.load(WORK / "train-contained.npz")
    d = np.load(WORK / "dev-contained.npz")
    learner = HistGradientBoostingClassifier(
        max_depth=4,
        max_leaf_nodes=10,
        min_samples_leaf=15,
        max_iter=100,
        early_stopping=False,
        l2_regularization=4.0,
        random_state=89543,
    ).fit(t["x"], t["y"][:, 0])
    w = first.fit.previous.prior.trees.export(learner)
    p = m.core.prob(w, d["x"])
    y = d["y"]
    if not np.allclose(p, learner.predict_proba(d["x"])[:, 1], atol=1e-7):
        raise ValueError("Export failed")
    curve = []
    for cut in np.arange(0.4, 0.996, 0.005):
        taken = set()
        selected = []
        for idx in np.argsort(-p, kind="stable"):
            if p[idx] < cut:
                break
            r, i, j = d["i"][idx]
            if (r, i) in taken or (r, j) in taken:
                continue
            taken.update(((r, i), (r, j)))
            selected.append(idx)
        if not selected:
            continue
        good, dc, du, lost, over = y[selected].sum(0)
        if not lost and not over and dc >= -0.20:
            curve.append(
                (len(selected) - 0.2 * du, float(cut), len(selected), float(dc), float(du))
            )
    _, cut, n, dc, du = max(curve + [(0, 1.0, 0, 0.0, 0.0)])
    np.savez_compressed(OUT / "contained.npz", **w)
    card = dict(
        weights=m.core.parent.whole.sha(OUT / "contained.npz"),
        cut=cut,
        train=len(t["x"]),
        development=len(y),
        devActions=n,
        devCoveredDeltaM=dc,
        devUnsupportedDeltaM=du,
    )
    old.corpus.save(OUT / "contained-selection.json", card)
    print(card, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "dev", "fit"))
    k = p.parse_args().stage
    if k == "fit":
        train()
    else:
        collect(k)
