"""A second check for the proposed parallel return. Only independent survey strips teach it."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_eave_height as photo
from ..roof_eave_layers import ccw
from . import freeze_eave_shadow_join as first
from .collect_eave_shadow_join import OUT, SPLIT, WORK, archive, digest, old, read, save
from .train_eave_layers import truth
from .train_interior_valleys import export

SEED = 161654
WEIGHTS = OUT / "compare.npz"
SPEC = OUT / "compare.json"


def profile(rgb, lines, g):
    pts, v = photo.rays(lines, g)
    pixels = photo.sample(
        rgb,
        pts[:, :, None, :]
        + v[:, None, None, :] * np.arange(-10, 11)[None, None, :, None] * 0.105,
    )
    light = pixels.mean(-1)
    h = np.log(pixels + 0.04)
    chroma = h - h.mean(axis=-1, keepdims=True)

    def regions(a):
        side = a.mean(1)
        return np.column_stack([side, a.std(1), a[:, :6].mean(1) - a[:, -6:].mean(1)])

    return np.column_stack(
        [
            regions(light),
            regions(photo.mag(pixels[:, :, 2:] - pixels[:, :, :-2])),
            regions(photo.mag(chroma[:, :, 2:] - chroma[:, :, :-2])),
            regions(np.abs(np.diff(light, axis=1))),
        ]
    ).astype("f4")


def features(rgb, a, b, g):
    old, new = np.split(profile(rgb, np.concatenate([a, b]), g), 2)
    # Difference only. No building identity, absolute position, direction or lengths.
    return new - old


def sample(job):
    idx, r = job
    x = r["input"]
    g = x["metresPerPixel"]
    _, full = truth(r)
    if full.geom_type != "Polygon" or full.is_empty or not full.is_valid:
        return None
    p = ccw(full.simplify(0.025 / g))
    a = np.stack([p, np.roll(p, -1, axis=0)], axis=1)
    width = photo.mag(a[:, 1] - a[:, 0]) * g
    rng = np.random.default_rng(SEED + idx)
    pick = rng.permutation(np.flatnonzero((width >= 2.7) & (width <= 25)))[:4]
    if not len(pick):
        return None
    lines = a[pick]
    start = lines[:, 0]
    d = lines[:, 1] - start
    used = np.minimum(0.8, rng.uniform(2.3, 6.8, len(lines)) / width[pick])
    t = rng.uniform(0.05, 0.95 - used)
    cut = start[:, None, :] + d[:, None, :] * np.stack([t, t + used], axis=1)[:, :, None]
    _, v = photo.rays(cut, g)
    sep = v[:, None, :] * rng.uniform(0.26, 0.53, (len(cut), 1, 1))
    here = cut + v[:, None, :] * rng.normal(0, 0.075, (len(cut), 1, 1))
    # A true edge is always one of the two samples. Both have the same registration error.
    before = np.concatenate([here + sep, here])
    after = np.concatenate([here, here - sep])
    val = features(np.asarray(archive.bank.image(x)), before, after, g)
    return np.column_stack([np.full(len(val), idx), np.arange(len(val)) < len(cut), val]).astype(
        "f4"
    )


def source():
    return {
        str(p): digest(p)
        for p in [
            Path(__file__),
            Path(photo.__file__),
            Path(first.__file__),
            Path(truth.__code__.co_filename),
            Path(export.__code__.co_filename),
            SPLIT,
            first.LOCK,
        ]
    }


def gather(part):
    if part not in ("train", "calibration"):
        raise ValueError(part)
    where = WORK / ("returns-" + part + ".npy")
    stamp = WORK / ("returns-" + part + ".json")
    if not where.exists():
        with ProcessPoolExecutor(4, initializer=old.infer.fit.data.fit.init) as pool:
            rows = pool.map(sample, enumerate(archive.data(part)), chunksize=24)
            z = np.vstack([v for v in rows if v is not None])
        np.save(where, z)
        save(stamp, dict(file=digest(where), source=source()))
    if read(stamp) != dict(file=digest(where), source=source()):
        raise ValueError("Unverified returns")
    data = np.load(where)
    return data[:, 2:], data[:, 1].astype(int), len(set(data[:, 0]))


def load():
    spec = read(SPEC)
    if spec["source"] != source() or digest(WEIGHTS) != spec["sha"]:
        raise ValueError("Invalid edge weights")
    return dict(np.load(WEIGHTS)), spec["threshold"]


def train():
    first.verify()
    x, y, n = gather("train")
    print(n, len(y))
    v, t, m = gather("calibration")
    estimator = HistGradientBoostingClassifier(
        max_iter=110,
        learning_rate=0.07,
        max_leaf_nodes=13,
        min_samples_leaf=32,
        l2_regularization=3.0,
        early_stopping=False,
        random_state=SEED,
    ).fit(x, y)
    weights = export(estimator)
    if not WEIGHTS.exists():
        np.savez_compressed(WEIGHTS, **weights)
    head = dict(np.load(WEIGHTS))
    for k in weights:
        np.testing.assert_array_equal(weights[k], head[k])
    prob = expit(photo.logits(v, head))
    np.testing.assert_allclose(prob, estimator.predict_proba(v)[:, 1], atol=1e-8)
    grid = [
        dict(
            cut=i / 100,
            yes=int(np.sum((prob >= i / 100) & (t == 1))),
            wrong=int(np.sum((prob >= i / 100) & (t == 0))),
        )
        for i in range(50, 101)
    ]
    threshold = next(row["cut"] for row in grid if row["wrong"] <= 0.02 * sum(t == 0))
    save(
        SPEC,
        dict(
            seed=SEED,
            source=source(),
            sha=digest(WEIGHTS),
            threshold=threshold,
            train=n,
            n=len(x),
            calibration=m,
            validation=len(t),
            grid=grid,
        ),
    )
    print(m, len(v), threshold, grid[round(100 * threshold) - 50])
    load()


if __name__ == "__main__":
    train()
