"""Fit a proposal selector on development roofs and choose its cutoff on separate sheets."""

import hashlib
import inspect
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely import area, intersection, polygons
from shapely.geometry import shape
from sklearn.ensemble import HistGradientBoostingClassifier

from .train_stepped_eaves import (
    OUT,
    SEED,
    WORK,
    bank,
    digest,
    export,
    feature_digest,
    logits,
    losses,
    manifest,
    model,
    read,
    save,
)


def signature():
    return hashlib.sha256(
        "".join(
            inspect.getsource(fn)
            for fn in (
                model.inputs,
                model.options,
                model.flare,
                model.details,
                model.material,
                model.continuation,
                model.describe,
                model.rectangles,
                losses,
                bank.survey,
            )
        ).encode()
    ).hexdigest()


def weights():
    record = read(OUT / "fit.json")
    if record["features"] != feature_digest() or record["survey"] != digest(OUT / "splits.json"):
        raise ValueError("Incompatible features")
    heads = []
    for name in ("inside", "stop"):
        path = OUT / (name + ".npz")
        if digest(path) != record["weights"][name]["sha"]:
            raise ValueError("Wrong weights")
        heads.append(dict(np.load(path)))
    return heads


def init():
    global heads
    heads = weights()
    cv2.setNumThreads(1)


def tasks(group):
    rows = bank.roster(group)
    if manifest(rows) != read(OUT / "splits.json")[group]:
        raise ValueError("Unknown cohort")
    for idx, (_, r) in enumerate(rows):
        if group == "train":
            # Include the real stepped examples and a stable sample of
            # simple controls. Do not read any calibration outcomes here.
            poly = shape(r["reference"]["levels"][0]["outline"]).simplify(
                0.12 / r["input"]["metresPerPixel"]
            )
            if len(poly.exterior.coords) == 5 and idx % 9 != 0:
                continue
        yield idx, r


def examples(job):
    idx, row = job
    p, lower, rgb, g, seed = bank.survey(row)
    out = []
    for kind, q in [("clean", p)] + [(k, r) for k, r in losses(p, g, seed) if k == "wing"]:
        opts, x = model.details(q, rgb, g, [], heads)
        if not opts:
            out.append((idx, kind, None, None))
            continue
        miss = p.difference(q)
        rects = polygons([a["rect"] for a in opts])
        covered = area(intersection(rects, miss))
        overlap = covered / area(rects)
        recall = covered / max(miss.area, 1e-5)
        low = (
            area(intersection(rects, lower)) / area(rects)
            if lower is not None
            else np.zeros_like(overlap)
        )
        out.append((idx, kind, x, np.column_stack([overlap, recall, low])))
    return out


def gather(group):
    X = []
    T = []
    keys = []
    with ProcessPoolExecutor(max_workers=5, initializer=init) as pool:
        for i, data in enumerate(pool.map(examples, tasks(group), chunksize=6)):
            for idx, kind, x, t in data:
                keys.append((idx, kind == "wing", len(t) if t is not None else 0))
                if x is not None:
                    X.append(x)
                    T.append(t)
            if i % 500 == 499:
                print(group, i + 1, flush=True)
    print(
        group,
        len(keys),
        "cases",
        sum(k[1] for k in keys),
        "wings",
        sum(k[2] for k in keys),
        "candidates",
    )
    np.savez(
        WORK / (group + ".npz"),
        keys=keys,
        x=np.vstack(X),
        t=np.vstack(T),
        signature=signature(),
        fit=digest(OUT / "fit.json"),
    )


def load(group):
    with np.load(WORK / (group + ".npz")) as z:
        if z["signature"].item() != signature() or z["fit"].item() != digest(OUT / "fit.json"):
            raise ValueError("Stale score data")
        return z["x"], z["t"], z["keys"]


def fit():
    x, t, keys = load("train")
    y = (t[:, 0] >= 0.85) & (t[:, 1] >= 0.55) & (t[:, 2] < 0.05)
    wt = np.where(y, 6.0, np.where(t[:, 2] > 0.08, 2.5, 1))
    # Fit this stage on observed candidates. The two existing scorers were
    # also trained on these sites, so measure the cascade only on other sites.
    clf = HistGradientBoostingClassifier(
        learning_rate=0.075,
        max_iter=110,
        max_leaf_nodes=15,
        min_samples_leaf=35,
        early_stopping=False,
        l2_regularization=1.5,
        random_state=SEED,
    )
    clf.fit(x, y.astype(int), sample_weight=wt)
    tree = export(clf)
    file = OUT / "selector.npz"
    if not file.exists():
        np.savez_compressed(file, **tree)
    head = dict(np.load(file))
    np.testing.assert_allclose(logits(x[::67], head), clf.decision_function(x[::67]), atol=1e-8)
    sources = np.repeat(keys[:, 0], keys[:, 2])
    meta = dict(
        signature=signature(),
        seed=SEED,
        sha=digest(file),
        fit=digest(OUT / "fit.json"),
        examples=len(x),
        levels=int((t[:, 2] > 0.05).sum()),
        roofs=len(set(sources.tolist())),
        supported=int(y.sum()),
        stepRoofs=len(set(sources[y].tolist())),
    )
    save(OUT / "selector.json", meta)
    print(meta)


if __name__ == "__main__":
    gather("train")
    fit()
    gather("calibration")
