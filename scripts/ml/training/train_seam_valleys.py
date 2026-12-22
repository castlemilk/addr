"""Fit an image-first crease classifier on separated training geography with surveyed valley labels."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import seam_valley_evidence as evidence
from ..scene_training import atomic_json
from . import seam_valley_cases as cases
from .train_valley_branches import export

panel = cases.panel
WEIGHTS = panel.WORK / "fitted.npz"
FIT = panel.WORK / "fit.json"


def matching(points, refs, g):
    """A vectorized near-neighbour label with the benchmark's finite-length and angle gates."""
    if not len(refs) or not len(points):
        return np.zeros(len(points), bool)
    p, q = np.asarray(points) * g, np.asarray(refs) * g
    u, lengths = evidence.previous.unit(p)
    v, s = evidence.previous.unit(q)
    pos = p[:, None] - q[None, :, :1]
    a = np.einsum("ijpk,jk->ijp", pos, v)
    b = np.einsum("ijpk,ik->ijp", q[None] - p[:, None, :1], u)
    # Endpoints of the shorter segment must be within half a metre of the finite
    # longer segment. Interval overlap must cover at least half of each segment.
    da = np.linalg.norm(
        pos - np.clip(a, 0, s[None, :, None])[:, :, :, None] * v[None, :, None], axis=3
    ).max(2)
    db = np.linalg.norm(
        q[None]
        - p[:, None, :1]
        - np.clip(b, 0, lengths[:, None, None])[:, :, :, None] * u[:, None, None],
        axis=3,
    ).max(2)
    oa = np.minimum(s, a.max(2)) - np.maximum(0, a.min(2))
    ob = np.minimum(lengths[:, None], b.max(2)) - np.maximum(0, b.min(2))
    return (
        (abs(u @ v.T) >= np.cos(np.deg2rad(10)))
        & (np.where(lengths[:, None] <= s, da, db) <= 0.5)
        & (oa >= 0.5 * s)
        & (ob >= 0.5 * lengths[:, None])
    ).any(1)


def input_tag():
    return hashlib.sha256(
        (cases.PARENT + cases.digest(evidence.__file__) + cases.digest(__file__)).encode()
    ).hexdigest()[:16]


def file(split, job):
    return panel.WORK / ("features-" + input_tag()) / split / ("-".join(job) + ".npz")


def task(arg):
    split, job = arg
    path = file(split, job)
    if path.exists():
        return
    cv2.setNumThreads(1)
    city = cases.data.region(job)
    xx, yy, meta, coords = [], [], [], []
    for uid, im, roof, g, refs, judge in cases.fit.old.cases(job):
        if not cases.data.selected(split, city, uid):
            continue
        base = cases.base(uid, city, im, roof, g)
        pool = evidence.pool(im, roof, g, base)
        points = pool.points
        hit = matching(points, refs["valley"], g)
        if judge is not None and len(points):
            lab = np.asarray(judge(points))
            lab = np.where(hit, 1, np.where(lab < 0, -1, lab == 3))
        else:
            lab = hit.astype(int)
        xx.append(pool.features)
        coords.append(points)
        yy.append(lab)
        meta.append(
            dict(
                uid=uid,
                region=city,
                g=g,
                base=base,
                refs=refs["valley"],
                n=len(points),
                kinds=pool.kinds,
                groups=pool.groups,
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.npz")
    np.savez_compressed(
        tmp,
        x=np.concatenate(xx),
        y=np.concatenate(yy).astype(np.int8),
        p=np.concatenate(coords),
        meta=np.frombuffer(json.dumps(meta, separators=(",", ":")).encode(), np.uint8),
    )
    os.replace(tmp, path)
    print(split, job[0], len(meta), sum(map(len, yy)), flush=True)


def records(split, job):
    with np.load(file(split, job), allow_pickle=False) as store:
        x, y, p = store["x"], store["y"], store["p"]
        meta = json.loads(store["meta"].tobytes())
        pos = 0
        for rec in meta:
            sl = slice(pos, pos + rec["n"])
            yield rec, evidence.Set(p[sl], rec["kinds"], rec["groups"], x[sl]), y[sl]
            pos = sl.stop


def fit_model():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from ..valley_branches import probabilities

    xx, yy, ww = [], [], []
    ids = []
    rng = np.random.default_rng(3001)
    known = positive = 0
    for job in sorted(cases.fit.old.jobs("train")):
        for rec, bundle, label in records("train", job):
            ids.append([rec["region"], rec["uid"]])
            known += int(np.sum(label >= 0))
            positive += int(np.sum(label == 1))
            if not len(label):
                continue
            use = (label == 1) | ((label == 0) & (rng.random(len(label)) < 0.70))
            if not use.any():
                continue
            # Limit the influence of repeated alternatives on large or articulated roofs.
            xx.append(bundle.features[use])
            yy.append(label[use])
            ww.extend(np.full(use.sum(), 1 / np.sqrt(max(1, len(label) / 80))))
    x, y = np.concatenate(xx), np.concatenate(yy)
    h = HistGradientBoostingClassifier(
        max_iter=190,
        max_leaf_nodes=25,
        max_depth=8,
        min_samples_leaf=30,
        learning_rate=0.065,
        l2_regularization=4.5,
        early_stopping=False,
        random_state=303,
    )
    h.fit(x, y, sample_weight=np.array(ww) * np.where(y == 1, 3, 1))
    params = export(h)
    candidate = panel.WORK / "pending-weights.npz"
    np.savez_compressed(candidate, features=np.array(evidence.NAMES), **params)
    with np.load(candidate, allow_pickle=False) as checkpoint:
        if not np.allclose(
            probabilities(x[:1500], checkpoint), h.predict_proba(x[:1500])[:, 1], atol=1e-7
        ):
            raise ValueError("Exported classifier differs from fitted tree weights")
    os.replace(candidate, WEIGHTS)
    val_ids = [
        [rec["region"], rec["uid"]]
        for job in sorted(cases.fit.old.jobs("validation"))
        for rec, _, _ in records("validation", job)
    ]
    if set(map(tuple, ids)) & set(map(tuple, val_ids)):
        raise ValueError("Training/calibration IDs overlap")
    atomic_json(
        FIT,
        dict(
            training=ids,
            validation=val_ids,
            trainAreas=sorted(cases.fit.old.jobs("train")),
            validationAreas=sorted(cases.fit.old.jobs("validation")),
            known=int(known),
            positives=int(positive),
            fitted=int(len(y)),
            weights=cases.digest(WEIGHTS),
            extractor=cases.digest(evidence.__file__),
            sourceTag=input_tag(),
        ),
    )
    print(
        "Fitted", len(ids), "roofs", positive, "positive of", known, "known candidates", flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["collect", "fit"])
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    if args.stage == "fit":
        fit_model()
    else:
        # Interleave large building tiles across workers instead of leaving them all to the end.
        with ProcessPoolExecutor(args.workers) as pool:
            list(
                pool.map(
                    task,
                    [
                        (s, j)
                        for s in ("train", "validation")
                        for j in sorted(cases.fit.old.jobs(s))
                    ],
                )
            )
