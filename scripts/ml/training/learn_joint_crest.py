"""Learn the benefit of a proposed whole drawing, including the second stroke it replaces."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import ridge_joint_crest as joint
from . import learn_crest_continuation as first
from .valley_span_metrics import measure

base = joint.base
old, OUT, WORK = first.old, first.OUT, first.WORK


def extract(job):
    split, r, b, marks = job
    cv2.setNumThreads(1)
    im, poly, g = old.fit.field.photo_roof(first.data.data.roofs.ROLE, r)
    frame = base.core.parent.Frame(im, poly, g)
    lines = b["lines"]
    ref = [(base.geom.base.path(q) * g).tolist() for q in marks]
    axes = base.paths(lines, g)
    orig = {i: p.tolist() for i, p in axes.items()}
    origscore = measure(ref, list(orig.values()))
    _, ends_before = first.data.prior.base.previous.test.ridge_matches(lines, marks, g)
    tips = list(base.tip_options(frame, lines, b["upstream"], b["edits"], b["mapping"]))
    joints = list(joint.candidates(frame, lines, tips))
    pairs = [(*v, None) for v in base.pair_options(frame, lines)]
    groups = defaultdict(list)
    for kind, options in (("pair", pairs), ("joint", joints)):
        for keep, drop, points, x, end in options:
            proposal = orig.copy()
            proposal.pop(drop)
            proposal[keep] = points.tolist()
            res = measure(ref, list(proposal.values()))
            lost = len(set(origscore["matches"]) - set(res["matches"]))
            dc = res["coveredM"] - origscore["coveredM"]
            du = res["unsupportedM"] - origscore["unsupportedM"]
            dr = len(res["matches"]) - len(origscore["matches"])
            lines_after = [
                dict(q, points=(points / g).tolist()) if i == keep else q
                for i, q in enumerate(lines)
                if i != drop
            ]
            _, ends_after = first.data.prior.base.previous.test.ridge_matches(lines_after, marks, g)
            past = sum(
                int(((ends_before[k] <= 0.5) & (ends_after[k] > 0.5)).sum())
                for k in ends_before.keys() & ends_after.keys()
            )
            pos = lost == 0 and dc >= -0.16 and du <= 0.25 and past == 0
            if end is not None:
                match = first.matching(points, [np.asarray(v) for v in ref])
                # A promoted endpoint must finish on a surveyed terminus.
                pos = (
                    pos
                    and match is not None
                    and np.linalg.norm(match[1][end] - points[end]) <= 0.50
                )
            groups[kind].append((x, [int(pos), dc, du, dr, past, lost], keep, drop))
    return groups


def collect(split):
    jobs = first.fit.training_jobs(split)
    with ProcessPoolExecutor(6) as pool:
        groups = list(pool.map(extract, jobs, chunksize=3))
    arr = {}
    for name in ("pair", "joint"):
        rows = [(j, *q) for j, group in enumerate(groups) for q in group[name]]
        arr[name + "X"] = np.stack([r[1] for r in rows]).astype("float32")
        arr[name + "Y"] = np.array([r[2] for r in rows])
        arr[name + "I"] = np.array([[r[0], r[3], r[4]] for r in rows])
    np.savez_compressed(WORK / (split + "-joint.npz"), **arr)
    print(split, len(jobs), {k: len(arr[k + "Y"]) for k in ("pair", "joint")}, flush=True)


def select():
    train = np.load(WORK / "train-joint.npz")
    dev = np.load(WORK / "dev-joint.npz")
    info = {}
    for name in ("pair", "joint"):
        x = train[name + "X"]
        y = train[name + "Y"]
        clf = HistGradientBoostingClassifier(
            max_depth=4,
            max_leaf_nodes=12,
            min_samples_leaf=15,
            l2_regularization=4.0,
            max_iter=120,
            learning_rate=0.065,
            early_stopping=False,
            random_state=75023,
        )
        clf.fit(x, y[:, 0])
        w = first.fit.previous.prior.trees.export(clf)
        dx = dev[name + "X"]
        dy = dev[name + "Y"]
        ids = dev[name + "I"]
        p = base.core.prob(w, dx)
        if not np.allclose(clf.predict_proba(dx)[:, 1], p, atol=1e-7):
            raise ValueError("Export failed")
        options = []
        for cut in np.arange(0.50, 0.991, 0.01):
            used = set()
            take = []
            for a in np.argsort(-p, kind="stable"):
                if p[a] < cut:
                    break
                row, i, j = ids[a]
                members = {(row, i), (row, j)}
                if used & members:
                    continue
                used |= members
                take.append(a)
            if not take:
                continue
            n = len(take)
            positive, dc, du, dm, overs, lost = dy[take].sum(axis=0)
            # Choose a drawing-level operating point on geographically separate
            # development roofs; guard lost matches, endpoint overshoot and total coverage.
            if lost > 0 or overs > 0 or dc < -0.20 or du > 0:
                continue
            value = n + dm * 10 + 0.8 * dc - 0.20 * du
            options.append((value, float(cut), n, float(dc), float(du), int(dm), int(overs)))
        _, cut, n, dc, du, dm, overs = max(options + [(0, 1.0, 0, 0.0, 0.0, 0, 0)])
        file = OUT / ("physical-" + name + ".npz")
        np.savez_compressed(file, **w)
        info[name] = dict(
            cut=cut,
            weights=base.core.parent.whole.sha(file),
            train=len(x),
            positives=int(y[:, 0].sum()),
            devOptions=len(dx),
            devActions=n,
            devCoveredDeltaM=dc,
            devUnsupportedDeltaM=du,
            devMatchesDelta=dm,
            devNewOver=overs,
        )
    old.corpus.save(
        OUT / "joint-selection.json",
        dict(heads=info, source=base.core.parent.whole.sha(Path(__file__))),
    )
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "dev", "select"))
    k = p.parse_args().stage
    if k == "select":
        select()
    else:
        collect(k)
