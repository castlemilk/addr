"""Learn reversals of unsupported extensions while preserving actual surveyed endpoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import ridge_extension_support as gate
from . import learn_joint_crest as joint

base = gate.base
first = joint.first
old, OUT, WORK = joint.old, joint.OUT, joint.WORK


def examples(job):
    _, r, b, marks = job
    cv2.setNumThreads(1)
    im, poly, g = old.fit.field.photo_roof(first.data.data.roofs.ROLE, r)
    f = base.core.parent.Frame(im, poly, g)
    lines = b["lines"]
    axes = base.paths(lines, g)
    earlier = base.prior.refine(im, poly, g, b["upstream"], (lines, b["edits"], b["mapping"]))[0]
    trials = {}
    for i, end, pt, _ in base.tip_options(f, lines, b["upstream"], b["edits"], b["mapping"]):
        trials[i, end, *np.round(pt, 4)] = [i, end, pt, False]
    for i in axes:
        for end in (0, 1):
            if lines[i]["points"][end] != earlier[i]["points"][end]:
                pt = base.geom.base.path(earlier[i])[end] * g
                trials[i, end, *np.round(pt, 4)] = [i, end, pt, True]
    refs = [base.geom.base.path(q) * g for q in marks]
    originals = [q.tolist() for q in refs]
    out = []
    for i, end, pt, real in trials.values():
        x = gate.features(f, lines, i, end, pt)
        if x is None:
            continue
        axis = axes[i]
        alt = axis.copy()
        alt[end] = pt
        before = joint.measure(originals, [axis.tolist()])
        after = joint.measure(originals, [alt.tolist()])
        dc = after["coveredM"] - before["coveredM"]
        du = after["unsupportedM"] - before["unsupportedM"]
        ref = first.matching(alt, refs)
        recover = False
        if ref is not None:
            target = ref[1][end]
            recover = np.linalg.norm(pt - target) + 0.12 < np.linalg.norm(axis[end] - target)
        new_match = len(set(after["matches"]) - set(before["matches"]))
        # Reversing an endpoint close to its true stop is a loss even if an adjacent duplicate also reached it.
        bad = du > 0.10 and dc < 0.10 and not recover and not new_match
        out.append((x, [int(bad), dc, du, int(recover), new_match, int(real)]))
    return out


def collect(split):
    jobs = first.fit.training_jobs(split)
    with ProcessPoolExecutor(6) as pool:
        parts = list(pool.map(examples, jobs, chunksize=3))
    rows = [q for part in parts for q in part]
    np.savez_compressed(
        WORK / (split + "-support.npz"),
        x=np.stack([x for x, y in rows]),
        y=np.array([y for x, y in rows]),
    )
    print(split, len(rows), flush=True)


def train():
    t = np.load(WORK / "train-support.npz")
    d = np.load(WORK / "dev-support.npz")
    clf = HistGradientBoostingClassifier(
        max_depth=4,
        max_leaf_nodes=10,
        min_samples_leaf=18,
        max_iter=110,
        l2_regularization=3,
        early_stopping=False,
        random_state=28451,
    ).fit(t["x"], t["y"][:, 0], sample_weight=1 + t["y"][:, -1] * 2.5)
    w = first.fit.previous.prior.trees.export(clf)
    p = base.core.prob(w, d["x"])
    y = d["y"]
    if not np.allclose(p, clf.predict_proba(d["x"])[:, 1], atol=1e-7):
        raise ValueError("Export failed")
    families = np.array([gate.family(x) for x in d["x"]])
    choices = []
    for family in range(3):
        curve = []
        for cut in np.arange(0.30, 0.996, 0.005):
            selected = (p >= cut) & (y[:, -1] == 1) & (families == family)
            if not selected.any():
                continue
            correct, covered, extra, recovered, matches, n = y[selected].sum(0)
            if not recovered and not matches and covered <= 0.15 and extra > 0:
                curve.append(
                    (extra - 3 * covered, float(cut), int(n), float(extra), float(covered))
                )
        choices.append(max(curve + [(0, 1.0, 0, 0.0, 0.0)]))
    file = OUT / "support.npz"
    np.savez_compressed(file, **w)
    card = dict(
        weights=base.core.parent.whole.sha(file),
        cuts=[v[1] for v in choices],
        train=len(t["y"]),
        development=len(y),
        devAccepted=[v[2] for v in choices],
        devRecoveredUnsupportedM=sum(v[3] for v in choices),
        devCoveredCostM=sum(v[4] for v in choices),
    )
    old.corpus.save(OUT / "support-selection.json", card)
    print(card, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "dev", "fit"))
    k = p.parse_args().stage
    if k == "fit":
        train()
    else:
        collect(k)
