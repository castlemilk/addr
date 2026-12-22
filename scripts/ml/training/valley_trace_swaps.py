"""Learn the incremental value and risk of exchanging one check on the same training roof."""

import argparse
import hashlib
import inspect
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment

from .. import valley_traces as model
from ..scene_training import atomic_json
from .train_fold_retrace import save_arrays
from .train_valley_branches import export, matching
from .train_valley_endpoints import labeled_roofs
from .train_valley_review import archive
from .train_valley_traces import baseline, feature_digest
from .valley_endpoint_cases import batches, source_digest
from .valley_review_confirmation import checksum
from .valley_trace_regions import WORK


def count(matches, ix):
    block = matches[:, ix]
    i, j = linear_sum_assignment(block, maximize=True)
    return int(block[i, j].sum())


def binding(job):
    compare_code = "".join(
        inspect.getsource(f)
        for f in (model.swaps, model.estimates, model.probability, matching, count, record)
    )
    return (
        source_digest(*job)
        + checksum(WORK / "fitted.npz")
        + feature_digest()
        + hashlib.sha256(compare_code.encode()).hexdigest()
    )


def record(job):
    k, region = job
    path = WORK / (k + "-" + region + "-swaps.npz")
    stamp = binding(job)
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if str(data["binding"]) == stamp:
                return
    with np.load(WORK / "fitted.npz", allow_pickle=False) as weights:
        par = dict(weights)
    saved = archive(*job)
    features, outcome, weights = [], [], []
    for ident, img, roof, g, refs, world, _ in labeled_roofs(job):
        tr, checks = baseline(saved[ident], img, roof, g)
        if not any(r.get("source") in ("surveyRanking", "junctionRanking") for r in checks):
            continue
        draw = tr["lines"]
        pts, _, x = model.proposals(img, roof, g, checks, draw)
        values = model.estimates(x, par)
        pairs, fx = model.swaps(pts, x, values, checks, draw, g)
        if not pairs:
            continue
        typed = [r["points"] for r in draw if r.get("kind") == "valley"]
        coords = world([*typed, *pts])
        matches = matching(np.asarray(refs).reshape(-1, 2, 2), coords)
        base = np.arange(len(typed) + len(checks))
        before = count(matches, base)
        labels = []
        for i, j in pairs:
            choice = base.copy()
            choice[len(typed) + i] = len(typed) + j
            labels.append(count(matches, choice) - before)
        features.append(fx)
        outcome.extend(labels)
        weights.extend(np.full(len(fx), 1 / np.sqrt(len(fx))))
    save_arrays(
        path,
        x=np.vstack(features),
        y=np.array(outcome),
        w=np.array(weights),
        binding=np.array(stamp),
    )
    print(k, len(outcome), sum(y > 0 for y in outcome), flush=True)


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    jobs = batches("train")
    groups = []
    for bern in (True, False):
        xs, ys, ws = [], [], []
        for j in jobs:
            if (j[1] == "bern") != bern:
                continue
            with np.load(WORK / (j[0] + "-" + j[1] + "-swaps.npz"), allow_pickle=False) as d:
                if str(d["binding"]) != binding(j):
                    raise ValueError("Changed training pool")
                xs.append(d["x"])
                ys.append(d["y"])
                ws.append(d["w"])
        groups.append((np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)))
    with np.load(WORK / "fitted.npz", allow_pickle=False) as d:
        params = dict(d)
    for key, target in (("gain", 1), ("loss", -1)):
        X, Y, W = [], [], []
        for x, y, w0 in groups:
            positive = y == target
            w = w0 * np.where(
                positive, 0.40 / max(1, w0[positive].sum()), 0.60 / max(1, w0[~positive].sum())
            )
            X.append(x)
            Y.append(positive)
            W.append(w)
        x, y, w = np.concatenate(X), np.concatenate(Y), np.concatenate(W)
        learner = HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=13,
            min_samples_leaf=35,
            learning_rate=0.08,
            l2_regularization=4,
            early_stopping=False,
            random_state=132,
        )
        with threadpool_limits(4):
            learner.fit(x, y, sample_weight=w * len(w) / w.sum())
        params.update({key + "_" + k: v for k, v in export(learner).items()})
    save_arrays(WORK / "compared.npz", **params)
    atomic_json(
        WORK / "swap-training.json",
        dict(
            rawWeights=checksum(WORK / "fitted.npz"),
            weights=checksum(WORK / "compared.npz"),
            training=[
                dict(
                    region=name,
                    swaps=len(y),
                    extraMatch=int((y == 1).sum()),
                    lostMatch=int((y == -1).sum()),
                )
                for name, (_, y, _) in zip(("Bern", "Christchurch"), groups, strict=True)
            ],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("record", "fit"))
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()
    if args.stage == "record":
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(record, batches("train")))
    else:
        fit()
