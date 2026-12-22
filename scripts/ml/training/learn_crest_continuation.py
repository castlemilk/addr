"""Fit the final single-ridge endpoint check on separate registered roofs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import ridge_continuation as model
from . import crest_continuation_roofs as data
from . import learn_ridge_stop_choice as fit

old, OUT, WORK = data.old, data.OUT, data.WORK


def matching(p, refs):
    v = model.unit(p[1] - p[0])
    size = np.linalg.norm(p[1] - p[0])
    best = None
    score = -1e6
    for k, q in enumerate(refs):
        w = model.unit(q[1] - q[0])
        cs = w @ v
        if abs(cs) < 0.968:
            continue
        q = q if cs > 0 else q[::-1]
        t = (q - p[0]) @ v
        lo = max(0, t[0])
        hi = min(size, t[1])
        if hi - lo < 0.42 * min(size, np.linalg.norm(q[1] - q[0])):
            continue
        # Compare the physical offsets over the interval the two lines actually share.
        sep = abs((p[0] + np.array([lo, hi])[:, None] * v - q[0]) @ model.geom.normal(w))
        if max(sep) > 0.58:
            continue
        s = (hi - lo) / max(size, t[1] - t[0]) - 0.65 * np.mean(sep)
        if s > score:
            score = s
            best = (k, q)
    return best


def extract(job):
    _, r, b, marks = job
    cv2.setNumThreads(1)
    im, shell, g = old.fit.field.photo_roof(data.data.roofs.ROLE, r)
    f = model.core.parent.Frame(im, shell, g)
    refs = [model.geom.base.path(m) * g for m in marks]
    lines = b["lines"]
    pp = model.paths(lines, g)
    matches = {i: matching(p, refs) for i, p in pp.items()}
    samples = []
    for i, end, new, x in model.tip_options(f, lines, b["upstream"], b["edits"], b["mapping"]):
        hit = matches[i]
        good = False
        loss = 0.0
        over = float(x[0])
        if hit is not None:
            q = hit[1]
            tip = q[end]
            v = model.unit(tip - q[1 - end])
            oldtip = pp[i][end]
            dist = np.linalg.norm(new - tip)
            signed = (new - tip) @ v
            prior = (oldtip - tip) @ v
            over = max(0, signed) - max(0, prior)
            loss = max(0, min(0, signed) - min(0, prior))
            good = dist <= 0.52 and signed <= 0.30 and np.linalg.norm(oldtip - tip) > dist + 0.16
        samples.append((x, int(good), float(loss), float(over)))
    return samples


def collect(split):
    jobs = fit.training_jobs(split)
    with ProcessPoolExecutor(6) as pool:
        groups = list(pool.map(extract, jobs, chunksize=3))
    samples = [r for group in groups for r in group]
    x = np.stack([r[0] for r in samples]).astype("float32")
    y = np.array([r[1:] for r in samples])
    np.savez_compressed(WORK / (split + "-examples.npz"), tipX=x, tipY=y)
    print(split, len(jobs), len(y), int(y[:, 0].sum()), flush=True)


def train():
    train = np.load(WORK / "train-examples.npz")
    dev = np.load(WORK / "dev-examples.npz")
    cuts = {}
    weights = {}
    stats = {}
    k = "tip"
    x, y = train[k + "X"], train[k + "Y"][:, 0]
    clf = HistGradientBoostingClassifier(
        max_iter=125,
        max_leaf_nodes=13,
        max_depth=5,
        learning_rate=0.072,
        min_samples_leaf=15,
        l2_regularization=4,
        early_stopping=False,
        random_state=57211,
    )
    clf.fit(x, y)
    w = fit.previous.prior.trees.export(clf)
    dx, dy = dev[k + "X"], dev[k + "Y"]
    proba = model.core.prob(w, dx)
    if not np.allclose(proba, clf.predict_proba(dx)[:, 1], atol=1e-7):
        raise ValueError("Export failed")
    candidates = []
    # Select on development roofs only, prioritising physical stop safety and preserving other crests.
    for t in np.arange(0.50, 0.996, 0.01):
        sel = proba >= t
        if sel.sum() < 3:
            continue
        bad = sel & (dy[:, 0] == 0)
        good = sel & (dy[:, 0] == 1)
        severe = bad & (dy[:, 2] > 0.5)
        utility = good.sum() - 3 * bad.sum() - 12 * severe.sum() - 4 * dy[bad, 2].clip(0).sum()
        candidates.append(
            (float(utility), float(t), int(good.sum()), int(bad.sum()), int(severe.sum()))
        )
    best = max(candidates + [(0.0, 1.0, 0, 0, 0)])
    cuts[k] = best[1]
    filename = OUT / (k + ".npz")
    np.savez_compressed(filename, **w)
    weights[k] = model.core.parent.whole.sha(filename)
    stats[k] = dict(
        train=len(x),
        trainPositive=int(y.sum()),
        development=len(dx),
        cut=best[1],
        devAcceptedPositive=best[2],
        devAcceptedOther=best[3],
        devAcceptedSevere=best[4],
    )
    print(k, stats[k], flush=True)
    old.corpus.save(
        OUT / "selection.json",
        dict(
            weights=weights,
            cuts=cuts,
            calibration=stats,
            priorModel="5c77eeb67e89a9b7",
            trainingRoofs=len(data.data.photos("train")),
            developmentRoofs=len(data.data.photos("dev")),
            trainingSource=model.core.parent.whole.sha(Path(__file__)),
            inputManifest=model.core.parent.whole.sha(data.data.OUT / "registration.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "dev", "fit"))
    stage = p.parse_args().stage
    if stage == "fit":
        train()
    else:
        collect(stage)
