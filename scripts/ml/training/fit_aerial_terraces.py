"""Learn wall appearance and the extent of straight terrace sides on separate source tiles."""

import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import roof_aerial_terraces as model
from . import terrace_samples as data
from .aerial_terrace_trial import WORK
from .fit_local_terraces import answers, exported, flat_flank, roster
from .small_eave_returns import shell, write
from .terrace_step_reference import surveyed_steps


def compatible(paths, refs):
    """Pairwise matching mask in metres used for training and shortlisting only."""
    if not len(paths) or not len(refs):
        return np.zeros((len(paths), len(refs)), bool)
    d = refs[:, 1] - refs[:, 0]
    lens = np.linalg.norm(d, axis=1)
    u = d / lens[:, None]
    v = paths[:, 1] - paths[:, 0]
    span = np.linalg.norm(v, axis=1)
    delta = paths[:, :, None] - refs[None, None, :, 0]
    t = (delta * u).sum(axis=3)
    lo, hi = t.min(axis=1), t.max(axis=1)
    overlap = (np.minimum(hi, lens) - np.maximum(lo, 0)).clip(min=0)
    # Cross-track discrepancy is evaluated only on the common span.
    h = (delta * (u[:, ::-1] * [-1, 1])).sum(axis=3)
    return (
        (abs((v / np.maximum(span[:, None], 1e-8)) @ u.T) > 0.965)
        & (abs(h.mean(axis=1)) < 0.40)
        & (abs(h).max(axis=1) < 0.85)
        & (overlap >= 0.55 * np.maximum(span[:, None], lens))
    )


def augment(readers, refs, allrefs, g):
    """Plateaus, offsets and narrower windows all sample the original real training imagery."""
    if not len(refs):
        return np.empty((0, 40)), np.empty(0, bool)
    delta = refs[:, 1] - refs[:, 0]
    n = delta[:, ::-1] * [-1, 1] / np.linalg.norm(delta, axis=1)[:, None]
    p = []
    y = []
    for start, end in ((0.03, 0.97), (0.06, 0.52), (0.47, 0.94)):
        q = refs[:, :1] + delta[:, None] * np.array([start, end])[None, :, None]
        q_ok = np.linalg.norm(q[:, 1] - q[:, 0], axis=1) * g >= 1.45
        for offset in (0, -1.25, 1.25):
            path = q + offset / g * n[:, None]
            ok = q_ok.copy()
            r = readers[0]
            side = r.sample(r.distance, (path - r.origin) * r.scale, [-0.48, 0.48], 9)
            ok &= (side.min(axis=2) > 0.13).mean(axis=1) >= 0.75
            if offset:
                ok &= ~compatible(path * g, allrefs * g).any(axis=1)
            p.extend(path[ok])
            y.extend([offset == 0] * int(ok.sum()))
    if not p:
        return np.empty((0, 40)), np.empty(0, bool)
    views = np.stack([model.appearance(r, np.array(p)) for r in readers])
    return np.column_stack([views.min(axis=0), views.max(axis=0)]), np.array(y)


def extract(job):
    from ..roof_terrace_evidence import RoofImage

    part, folder, row = job
    cv2.setNumThreads(1)
    path = WORK / "features" / part / (row["id"] + ".npz")
    if path.exists():
        return
    im, peers = data.bank.aerial.photographs(folder, row)
    g, roof = row["g"], shell(row)
    readers = [RoofImage(img, roof, g) for img in [im, *peers]]
    p, s = model.candidates(readers, roof, g)
    x = model.describe(readers, p, s)
    a = answers(folder)[row["id"]]
    tri = np.asarray(a["mesh"])
    ref = surveyed_steps(tri, a["pixelOrigin"], g)
    level = flat_flank(ref, tri, a["pixelOrigin"], g)
    ref_flat = ref[level]
    y = compatible(p * g, ref_flat * g).any(axis=1)
    aux, ay = (
        augment(readers, ref_flat, ref, g)
        if part == "train"
        else (np.empty((0, 40)), np.empty(0, bool))
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        p=p * g,
        s=s,
        x=x,
        y=y,
        ref=ref * g,
        aux=aux,
        ay=ay,
        family=data.surface_label(tri)[0],
        tile=row["tile"],
    )


def extract_all():
    train, val = roster("train"), roster("validation")
    if {r[2]["id"] for r in train} & {r[2]["id"] for r in val}:
        raise ValueError("A training roof reached calibration")
    with ProcessPoolExecutor(max_workers=7) as pool:
        for n, _ in enumerate(pool.map(extract, train + val, chunksize=2), 1):
            if n % 125 == 0:
                print(n, flush=True)


def cached(part):
    rows = []
    for _, _, row in roster(part):
        with np.load(WORK / "features" / part / (row["id"] + ".npz")) as r:
            rows.append(dict(r, id=row["id"]))
    return rows


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier

    train = cached("train")
    present = [r for r in train if len(r["x"])]
    x = np.vstack([r["x"] for r in present])
    y = np.concatenate([r["y"] for r in present])
    base = np.concatenate(
        [np.full(len(r["x"]), 1 / np.sqrt(max(10, len(r["x"])))) for r in present]
    )
    base /= base.mean()
    aux = np.vstack([r["aux"] for r in train])
    ay = np.concatenate([r["ay"] for r in train])
    weights = {}
    for name, features, labels, sample_weight in (
        (
            "wall",
            np.vstack([x[:, :40], aux]),
            np.r_[y, ay],
            np.r_[base, np.ones(len(ay))] * np.where(np.r_[y, ay], 3.0, 1.0),
        ),
        ("span", x, y, base * np.where(y, 4.0, 1.0)),
    ):
        tree = HistGradientBoostingClassifier(
            max_iter=115,
            learning_rate=0.085,
            max_leaf_nodes=18,
            min_samples_leaf=24,
            l2_regularization=3.0,
            early_stopping=False,
            random_state=71,
        )
        tree.fit(features, labels, sample_weight=sample_weight)
        weights.update(exported(tree, name))
        np.testing.assert_allclose(
            model.predict_head(features[:180], weights, name),
            tree.predict_proba(features[:180])[:, 1],
            atol=1e-9,
        )
    dest = WORK / "weights.npz"
    np.savez_compressed(dest, **weights)
    val = roster("validation")
    write(
        WORK / "fit.json",
        dict(
            fitIds=sorted(r["id"] for r in train),
            calibrationIds=sorted(r[2]["id"] for r in val),
            fitTiles=sorted({str(r["tile"]) for r in train}),
            calibrationTiles=sorted({r[2]["tile"] for r in val}),
            rows=len(y),
            positive=int(y.sum()),
            appearanceWindows=len(ay),
            positiveWindows=int(ay.sum()),
            weightsSha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        ),
    )
    print("fit", len(train), len(y), int(y.sum()), len(ay), int(ay.sum()), flush=True)


def square_row(job):
    from .aerial_terrace_trial import inputs
    from .prepare_roof_crests import surveyed_crests
    from .roof_cover_return_batch import aerial

    part, folder, row = job
    _, _, roof, g, readers = inputs(job)
    x = model.square_features(readers, roof, g)
    if x is None:
        return None
    a = answers(folder)[row["id"]]
    tri = np.asarray(a["mesh"])
    ref = surveyed_steps(tri, a["pixelOrigin"], g)
    crests = surveyed_crests(tri)
    any_edge = bool(
        len(ref) or len(crests["ridge"]) or len(crests["hip"]) or len(aerial.surveyed_valleys(tri))
    )
    return (
        part,
        row["id"],
        row["tile"],
        x[0],
        data.surface_label(tri)[0] == "low" and not any_edge,
        any_edge,
    )


def fit_square():

    from sklearn.ensemble import HistGradientBoostingClassifier

    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [
            r
            for r in pool.map(square_row, roster("train") + roster("validation"), chunksize=7)
            if r is not None
        ]
    tr = [r for r in rows if r[0] == "train"]
    va = [r for r in rows if r[0] == "validation"]
    x = np.stack([r[3] for r in tr])
    y = np.array([r[4] for r in tr])
    tree = HistGradientBoostingClassifier(
        max_iter=65,
        max_leaf_nodes=9,
        min_samples_leaf=15,
        learning_rate=0.08,
        l2_regularization=2,
        early_stopping=False,
        random_state=72,
    ).fit(x, y)
    w = exported(tree, "single")
    np.savez_compressed(WORK / "single-weights.npz", **w)
    score = model.predict_head(np.stack([r[3] for r in va]), w, "single")
    write(
        WORK / "single-validation.json",
        dict(
            fit=len(tr),
            positive=int(y.sum()),
            rows=[
                dict(id=r[1], tile=r[2], single=bool(r[4]), hasEdges=bool(r[5]), score=float(sc))
                for r, sc in zip(va, score, strict=True)
            ],
        ),
    )
    print(len(tr), int(y.sum()), len(va), flush=True)


def bay_row(job):
    from .aerial_terrace_trial import inputs

    part, folder, row = job
    _, _, roof, g, readers = inputs(job)
    p, x = model.bay_observations(readers, roof, g)
    a = answers(folder)[row["id"]]
    tri = np.asarray(a["mesh"])
    ref = surveyed_steps(tri, a["pixelOrigin"], g)
    y = compatible(p * g, ref[flat_flank(ref, tri, a["pixelOrigin"], g)] * g).any(axis=1)
    dest = WORK / "bays" / part / (row["id"] + ".npz")
    dest.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest, p=p * g, x=x, y=y)


def fit_bays():
    from sklearn.ensemble import HistGradientBoostingClassifier

    with ProcessPoolExecutor(max_workers=5) as pool:
        for _ in pool.map(bay_row, roster("train") + roster("validation"), chunksize=5):
            pass
    x = []
    y = []
    for f in sorted((WORK / "bays/train").glob("*.npz")):
        with np.load(f) as r:
            if len(r["p"]):
                x.append(r["x"])
                y.extend(r["y"])
    x = np.vstack(x)
    y = np.array(y)
    tree = HistGradientBoostingClassifier(
        max_iter=90,
        max_leaf_nodes=10,
        min_samples_leaf=16,
        learning_rate=0.07,
        l2_regularization=3.0,
        early_stopping=False,
        random_state=74,
    )
    tree.fit(x, y, sample_weight=np.where(y, 3.0, 1.0))
    param = exported(tree, "bay")
    np.testing.assert_allclose(
        model.predict_head(x[:120], param, "bay"), tree.predict_proba(x[:120])[:, 1], atol=1e-9
    )
    np.savez_compressed(WORK / "bay-weights.npz", **param)
    print(len(x), int(y.sum()), flush=True)


def fit_confirmed():
    from sklearn.ensemble import HistGradientBoostingClassifier

    ready = []
    labels = []
    mass = []
    for r in cached("train"):
        x = r["x"]
        if not len(x):
            continue
        anchor = (r["s"] >= 2) | ((x[:, 42] < np.log1p(0.75)) & (x[:, 43] < 0.40))
        good = model.supported_closures(r["p"], r["s"], x, anchor, 1)
        if good.any():
            ready.append(x[good])
            labels.extend(r["y"][good])
            mass.extend([1 / np.sqrt(good.sum())] * int(good.sum()))
    x = np.vstack(ready)
    y = np.asarray(labels)
    tree = HistGradientBoostingClassifier(
        max_iter=75,
        max_leaf_nodes=10,
        min_samples_leaf=17,
        learning_rate=0.08,
        l2_regularization=3,
        early_stopping=False,
        random_state=75,
    )
    tree.fit(x, y, sample_weight=np.asarray(mass) * np.where(y, 3.0, 1.0) / np.mean(mass))
    np.savez_compressed(WORK / "closure-weights.npz", **exported(tree, "closure"))
    print(len(x), int(y.sum()), len(ready), flush=True)


if __name__ == "__main__":
    import argparse
    import os
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    stages = {
        "features": extract_all,
        "fit": fit,
        "square": fit_square,
        "bays": fit_bays,
        "closures": fit_confirmed,
    }
    parser.add_argument("stage", choices=list(stages))
    stages[parser.parse_args().stage]()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
