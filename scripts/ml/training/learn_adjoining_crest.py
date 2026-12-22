"""Train far-side resumption and its end wall on intact, separate roof photos with withheld crest tails."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import ridge_adjoining_roof as model
from . import learn_crest_continuation as first

base = model.base
old, OUT, WORK = first.old, first.OUT, first.WORK


def examples(job):
    _, r, b, marks = job
    cv2.setNumThreads(1)
    im, poly, g = old.fit.field.photo_roof(first.data.data.roofs.ROLE, r)
    frame = base.core.parent.Frame(im, poly, g)
    refs = [base.geom.base.path(m) * g for m in marks]
    seeds = [(p, True) for p in refs] + [(p, False) for p in base.paths(b["lines"], g).values()]
    out = []
    for p, marked in seeds:
        if np.linalg.norm(p[1] - p[0]) < 4:
            continue
        for q in (p, p[::-1]):
            u = base.unit(q[1] - q[0])
            n = base.geom.normal(u)
            for off in (0, -0.85, 0.85) if marked else (0,):
                seed = q + off * n
                # Retain the incoming half of the observed crest. Neither the
                # finite far end nor the status of the unused half enters inference.
                seed = np.stack([seed[0], 0.5 * (seed[0] + seed[1])])
                axis = model.outgoing(frame, seed[1], u)
                if axis is None:
                    continue
                x = model.features(frame, axis, seed)
                if x is None:
                    continue
                match = first.matching(axis, refs)
                good = match is not None and np.linalg.norm(match[1][1] - axis[1]) <= 0.52
                out.append((x, int(good)))
    return out


def collect(split):
    jobs = first.fit.training_jobs(split)
    with ProcessPoolExecutor(6) as pool:
        parts = list(pool.map(examples, jobs, chunksize=3))
    rows = [k for roof in parts for k in roof]
    np.savez_compressed(
        WORK / (split + "-adjoining.npz"),
        x=np.stack([x for x, y in rows]),
        y=np.array([y for x, y in rows]),
    )
    print(split, len(rows), sum(y for x, y in rows), flush=True)


def train():
    t = np.load(WORK / "train-adjoining.npz")
    d = np.load(WORK / "dev-adjoining.npz")
    learner = HistGradientBoostingClassifier(
        max_depth=4,
        max_leaf_nodes=12,
        min_samples_leaf=20,
        max_iter=130,
        early_stopping=False,
        l2_regularization=3,
        random_state=70923,
    ).fit(t["x"], t["y"])
    w = first.fit.previous.prior.trees.export(learner)
    prob = base.core.prob(w, d["x"])
    y = d["y"].astype(bool)
    if not np.allclose(prob, learner.predict_proba(d["x"])[:, 1], atol=1e-7):
        raise ValueError("Export failed")
    family = np.array([model.visible_cap(x) for x in d["x"]])
    choices = []
    for arm in (False, True):
        curve = []
        for cut in np.arange(0.30, 0.995, 0.01):
            accepted = (prob >= cut) & (family == arm)
            tp = int((accepted & y).sum())
            fp = int((accepted & ~y).sum())
            if tp >= 3 and fp <= tp * 0.06:
                curve.append((tp - 4 * fp, float(cut), tp, fp))
        choices.append(max(curve + [(0.0, 1.0, 0, 0)]))
    np.savez_compressed(OUT / "adjoining.npz", **w)
    card = dict(
        weights=base.core.parent.whole.sha(OUT / "adjoining.npz"),
        cuts=[v[1] for v in choices],
        devCorrect=[v[2] for v in choices],
        devFalse=[v[3] for v in choices],
        train=len(t["y"]),
        trainPositive=int(t["y"].sum()),
        development=len(y),
        devPositive=int(y.sum()),
    )
    old.corpus.save(OUT / "adjoining-selection.json", card)
    print(card, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "dev", "fit"))
    s = p.parse_args().stage
    if s == "fit":
        train()
    else:
        collect(s)
