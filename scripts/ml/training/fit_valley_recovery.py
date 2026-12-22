"""Fit branch acceptance on survey and laser training roofs, including the v13 drawing's mistakes."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import valley_recovery_evidence as evidence
from .. import valley_span_agreement as parent
from ..scene_training import atomic_json
from .continuity_cases import cases
from .edit_crest_weights import proximity
from .fit_valley_network import case_keys
from .prepare_direct_valleys import digest
from .prepare_roof_crests import jobs
from .train_valley_branches import export

WORK = Path(".run/roof-valley-recovery")
REPORT = Path("docs/mooroolbark-residential/valley-recovery-v14")
REGISTRATION = parent.REGISTRATION.with_name("valley-recovery-v14.json")


def training_rows(pool, refs, classify, g, rng):
    x, pts = pool.features, pool.points
    hit = proximity(pts, refs["valley"], g)
    n = len(pool.existing)
    # Keep hard negatives with convincing geometry, as well as ordinary measured image seams.
    proposals = np.arange(n, len(pts))
    hard = proposals[np.argsort(-x[proposals, -len(evidence.EXTRA_FEATURES)], kind="stable")[:32]]

    def subset(ids, count):
        return rng.choice(ids, min(count, len(ids)), replace=False)

    keep = np.unique(
        np.r_[
            np.arange(n),
            subset(np.flatnonzero(hit), 40),
            hard,
            subset(proposals[x[proposals, -3] == 1], 28),
            subset(proposals, 48),
        ]
    )
    y = hit[keep].astype(int)
    unknown = np.zeros(len(keep), bool)
    if classify is not None:
        c = classify(pts[keep])
        unknown = (c < 0) & ~hit[keep]
        y |= c == 3
    return x[keep][~unknown], y[~unknown], int(unknown.sum())


def collect(job):
    cv2.setNumThreads(1)
    folder = WORK / "training"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / ("-".join(job) + ".npz")
    rows, labels, ids, skipped = [], [], [], 0
    for uid, photo, roof, g, refs, classify in cases(job):
        ids.append(uid)
        base = parent.predict(photo, roof, g)
        pool = evidence.measure(photo, roof, g, base)
        if pool is None:
            continue
        seed = hashlib.sha256(("/".join(job) + "/" + uid).encode()).digest()[:8]
        x, y, unknown = training_rows(
            pool, refs, classify, g, np.random.default_rng(int.from_bytes(seed))
        )
        rows.append(x)
        labels.append(y)
        skipped += unknown
    tmp = target.with_suffix(f".{os.getpid()}.npz")
    np.savez_compressed(
        tmp,
        x=np.concatenate(rows),
        y=np.concatenate(labels),
        skipped=skipped,
        ids=json.dumps(case_keys(job, ids)),
        source=digest(evidence.__file__),
        parent=digest(parent.REGISTRATION),
    )
    os.replace(tmp, target)
    print(job, len(ids), len(np.concatenate(labels)), flush=True)
    return target


def train(workers):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(collect, jobs("train")))
    x, y, keys, unknown = [], [], [], 0
    for path in parts:
        with np.load(path, allow_pickle=False) as blob:
            if str(blob["source"]) != digest(evidence.__file__) or str(blob["parent"]) != digest(
                parent.REGISTRATION
            ):
                raise ValueError("Evidence changed during training")
            x.append(blob["x"])
            y.append(blob["y"])
            keys.extend(json.loads(str(blob["ids"])))
            unknown += int(blob["skipped"])
    x, y = np.concatenate(x), np.concatenate(y)
    if len(keys) != len(set(map(tuple, keys))):
        raise ValueError("Duplicate training roof")
    clf = HistGradientBoostingClassifier(
        max_iter=130,
        max_leaf_nodes=23,
        max_depth=6,
        min_samples_leaf=35,
        learning_rate=0.075,
        l2_regularization=5,
        early_stopping=False,
        random_state=1414,
    )
    with threadpool_limits(limits=3):
        clf.fit(x, y, sample_weight=np.where(y, 3.0, 1.0))
        weights = export(clf)
        sample = x[:: max(1, len(y) // 800)]
        if not np.allclose(
            evidence.branch.probabilities(sample, weights),
            clf.predict_proba(sample)[:, 1],
            atol=1e-8,
        ):
            raise ValueError("Numerical export differs from fitted model")
    np.savez(WORK / "weights.npz", **weights)
    atomic_json(
        WORK / "training.json",
        dict(
            roofs=len(keys),
            ids=sorted(keys),
            areas=jobs("train"),
            positive=int(y.sum()),
            negative=int((1 - y).sum()),
            unknown=unknown,
            features=x.shape[1],
            source=digest(evidence.__file__),
            parent=digest(parent.REGISTRATION),
            weights=digest(WORK / "weights.npz"),
        ),
    )
    print(
        "Fitted",
        len(keys),
        "roofs",
        len(x),
        "labelled segments",
        int(y.sum()),
        "valleys",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    train(parser.parse_args().workers)
