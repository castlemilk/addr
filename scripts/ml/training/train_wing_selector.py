"""Rank complete candidate wings against hard negatives from surveyed roof levels."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.geometry import Polygon

from ..roof_level_support import segments
from ..roof_missing_wings import proposals
from ..roof_wing_continuity import wing_features
from .train_level_support import losses, shifted_side
from .train_wing_continuity import (
    LEVELS,
    OUT,
    WORK,
    digest,
    infer,
    roster,
    survey,
    write,
)


def examples(job):
    idx, s, training = job
    cv2.setNumThreads(1)
    info = survey(s)
    if not info:
        return []
    roof, low, rgb, g, seed = info
    lines = segments(rgb, g)
    cases = [("complete", roof), *losses(roof, g, seed)]
    if training:
        cases += [(k, p) for k, p in losses(roof, g, seed + 2) if k == "wing"]
    cases += list(shifted_side(roof, g, np.random.default_rng(seed + 148)))
    rng = np.random.default_rng(seed + 136)
    rows = []
    for name, p in cases:
        if training and name in ("corner", "side") and rng.random() > 0.14:
            continue
        missing = roof.difference(p)
        key = idx * 10 + ("complete", "corner", "wing", "side").index(name)
        opts = []
        meta = []
        for i, opt in enumerate(proposals(rgb, p, g)):
            if opt.kind != "wing":
                continue
            add = Polygon(opt.points)
            hit = missing.intersection(add).area
            share = hit / add.area
            iou = hit / (missing.area + add.area - hit)
            risk = add.intersection(low).area / add.area if low is not None else 0.0
            if training and name == "complete" and risk < 0.15 and rng.random() > 0.50:
                continue
            opts.append(opt)
            meta.append([key, i, share, iou, risk, add.area * g * g])
        if opts:
            rows.append((wing_features(rgb, g, p, opts, lines), meta))
    return rows


def extract(group, pool):
    x = []
    t = []
    for j, batch in enumerate(
        pool.map(examples, [(i, s, group == "train") for i, s in roster(group)], chunksize=12)
    ):
        for f, m in batch:
            x.append(f)
            t.extend(m)
        if j % 1500 == 1499:
            print(group, j + 1, flush=True)
    a = np.vstack(x)
    if not np.isfinite(a).all():
        raise ValueError("Invalid features")
    np.savez(
        WORK / (group + "-selector.npz"),
        x=a,
        t=np.array(t),
        ids=digest(LEVELS / (group + "-ids.json")),
    )
    print(group, a.shape, flush=True)


def table(group):
    with np.load(WORK / (group + "-selector.npz")) as data:
        if str(data["ids"]) != digest(LEVELS / (group + "-ids.json")):
            raise ValueError("Changed split")
        return data["x"], data["t"]


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .train_interior_valleys import export

    x, t = table("train")
    over = t[:, 4] >= 0.15
    hit = (t[:, 3] >= 0.65) & (t[:, 2] >= 0.75) & ~over
    clf = HistGradientBoostingClassifier(
        max_iter=132,
        max_leaf_nodes=13,
        min_samples_leaf=24,
        l2_regularization=1.8,
        learning_rate=0.08,
        early_stopping=False,
        random_state=439,
    )
    clf.fit(x, hit, sample_weight=np.where(over, 3.0, np.where(hit, 6.0, 1.0)))
    w = export(clf)
    u, v = table("calibration")
    prob = infer(u, w)
    np.testing.assert_allclose(prob, clf.predict_proba(u)[:, 1], atol=1e-6)
    np.savez_compressed(OUT / "selector.npz", **w)
    info = dict(
        roofs=len(np.unique(t[:, 0] // 10)),
        examples=len(t),
        positives=int(hit.sum()),
        levels=int(over.sum()),
        trainingIds=digest(LEVELS / "train-ids.json"),
        calibrationIds=digest(LEVELS / "calibration-ids.json"),
        sha256=digest(OUT / "selector.npz"),
    )
    write(OUT / "selector.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["extract", "fit", "all"])
    parser.add_argument("groups", nargs="*")
    args = parser.parse_args()
    if args.mode != "fit":
        with ProcessPoolExecutor(5) as pool:
            for group in args.groups or ["train", "calibration"]:
                extract(group, pool)
    if args.mode != "extract":
        fit()
