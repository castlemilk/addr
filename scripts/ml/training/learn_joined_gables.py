"""Learn finite shared-roof choices and calibrate extra drawings on separate buildings."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .. import joined_gable as model
from . import joined_gable_roofs as data
from . import learn_boundary_ridges as old_fit

cases, old, WORK, OUT = data.cases, data.old, data.WORK, data.OUT


def side_scores(paths, ref):
    unique, ix = np.unique(paths.reshape(-1, 4), axis=0, return_inverse=True)
    p = unique.reshape(-1, 2, 2)
    v = ref[1] - ref[0]
    n = np.linalg.norm(v)
    u = v / n
    tests = np.array([old_fit.distance(z, ref) for z in p], float)
    delta = p - ref
    along = (p - ref[0]) @ u
    lateral = np.abs(delta @ model.geo.normal(u)).max(1)
    length = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
    direction = (p[:, 1] - p[:, 0]) / length[:, None]
    cosine = direction @ u
    overlap = (np.minimum(along[:, 1], n) - np.maximum(along[:, 0], 0)).clip(0)
    alignment = np.exp(-1.9 * (lateral / 0.65) ** 1.5) * np.clip((cosine - 0.92) / 0.08, 0, 1)
    cover = (overlap / n).clip(0, 1) * alignment
    support = (overlap / length).clip(0, 1) * alignment
    error = np.linalg.norm(delta, axis=2).max(1)
    return np.column_stack([tests, cover, support, np.exp(-error / 1.15) * alignment])[ix]


def targets(paths, refs):
    y = np.zeros((len(paths), 4), "float32")
    for r in refs:
        a = side_scores(paths[:, 0], r["source"])
        b = side_scores(paths[:, 1], r["peer"])
        both = a[:, 0] * b[:, 0]
        full = a[:, 1] * b[:, 1]

        def f1(v):
            return 2 * v[:, 2] * v[:, 3] / np.maximum(0.001, v[:, 2] + v[:, 3])

        quality = (
            0.18 * both
            + 0.11 * full
            + 0.29 * np.minimum(f1(a), f1(b))
            + 0.19 * f1(b)
            + 0.14 * b[:, 4]
            + 0.09 * a[:, 4]
        )
        y = np.maximum(y, np.column_stack([both, quality, b[:, 3], b[:, 1]]))
    return y


def example(job):
    split, r = job
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    im = cases.image(r)
    exposure = None if split == "single-dev" else data.second(r)
    pair = old_fit.reverse(r) if r.get("reverse") else r
    # The old detector accepts individual drawings in the same native frame as the two footprints.
    a = cases.prior.footprint(pair["sourceEave"])
    item = dict(id=pair["peer"], eave=pair["peerEave"], independentRidges=pair["peerLines"])
    pack = model.enumerate_paths(im, a, pair["g"], pair["sourceLines"], item, exposure)
    refs, _ = cases.reference(pair)
    info = dict(
        source=pair["source"],
        peer=pair["peer"],
        tile=pair["tile"],
        truth=[r["peer"].tolist() for r in refs],
        sourceTruth=[r["source"].tolist() for r in refs],
        n=0,
    )
    if pack is None:
        return info, None
    info["n"] = len(pack.paths)
    return info, dict(x=pack.x, paths=pack.paths, prior=pack.prior, y=targets(pack.paths, refs))


def collect(split):
    if split not in ("train", "dev", "prior-dev", "single-dev"):
        raise ValueError("Evaluation imagery stays outside fitting")
    rows = (
        cases.records("dev")
        if split == "prior-dev"
        else data.previous.records("dev" if split == "single-dev" else split)
    )
    with ProcessPoolExecutor(6) as pool:
        records = list(
            pool.map(
                example,
                [(split, dict(r, reverse=rev)) for r in rows for rev in (False, True)],
                chunksize=3,
            )
        )
    ds = [s for _, s in records if s is not None]
    np.savez_compressed(
        WORK / (split + ".npz"), **{k: np.concatenate([s[k] for s in ds]) for k in ds[0]}
    )
    old.corpus.save(WORK / (split + "-index.json"), [q for q, _ in records])
    print(split, len(rows), "pairs", sum(r["n"] for r, _ in records), "finite choices", flush=True)


def packed(split):
    with np.load(WORK / (split + ".npz"), allow_pickle=False) as ds:
        return old.read(WORK / (split + "-index.json")), dict(ds)


def fit():
    rows, ds = packed("train")
    weights = {}
    weight = []
    rng = np.random.default_rng(89431)
    sample = []
    n = 0
    for r in rows:
        ct = r["n"]
        if ct:
            y = ds["y"][n : n + ct]
            old_draw = ds["prior"][n : n + ct]
            # Equalise roof contributions. Retain hard parallel alternatives and different remote ends.
            chosen = set(np.flatnonzero(old_draw).tolist())
            for mask, count in (
                (y[:, 0] > 0.5, 45),
                ((y[:, 0] < 0.5) & (y[:, 1] > 0.14), 60),
                ((y[:, 1] <= 0.14), 48),
            ):
                options = np.flatnonzero(mask)
                chosen.update(rng.choice(options, min(len(options), count), replace=False).tolist())
            ids = np.asarray(sorted(chosen))
            sample.extend((ids + n).tolist())
            weight.extend([1 / np.sqrt(len(ids))] * len(ids))
        n += ct
    x = ds["x"][sample]
    labels = ds["y"][sample]
    w = np.array(weight)
    w /= w.mean()
    for k, col in (("match", 0), ("quality", 1), ("support", 2), ("complete", 3)):
        classify = k in ("match", "complete")
        cls = HistGradientBoostingClassifier if classify else HistGradientBoostingRegressor
        tree = cls(
            max_iter=135,
            max_depth=4,
            max_leaf_nodes=14,
            min_samples_leaf=23,
            learning_rate=0.065,
            l2_regularization=3,
            early_stopping=False,
            random_state=8223,
        )
        tree.fit(x, labels[:, col], sample_weight=w)
        head = old_fit.fit.previous.prior.trees.export(tree)
        p = OUT / (k + ".npz")
        np.savez_compressed(p, **head)
        weights[k] = data.sha(p)
        z = x[::23]
        expected = tree.predict_proba(z)[:, 1] if classify else tree.predict(z)
        actual = (
            model.parent.base.base.core.prob(head, z)
            if classify
            else model.parent.base.base.core.parent.endpoint_score(head, z)
        )
        if not np.allclose(expected, actual, atol=1e-7):
            raise ValueError("Changed exported weights")
    old.corpus.save(
        OUT / "heads.json",
        dict(
            weights=weights,
            field=data.sha(OUT / "gable-field.npz"),
            rows=len(rows) // 2,
            examples=len(x),
            allChoices=len(ds["x"]),
            parent=data.PARENT.name,
        ),
    )
    print("Fitted", len(x), "sampled alternatives on", len(rows) // 2, "real pairs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "train", "dev", "prior-dev", "single-dev"))
    s = p.parse_args().stage
    if s == "fit":
        fit()
    else:
        collect(s)
