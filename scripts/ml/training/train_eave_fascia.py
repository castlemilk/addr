"""Learn on different stepped buildings from the same locked split."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_eave_fascia as model
from ..roof_eave_layers import ccw, mag, unit
from .collect_eave_shadow_join import archive, digest, old, read, save
from .reserve_eave_fascia import OUT, SPLIT, WORK, check
from .train_eave_layers import truth
from .train_interior_valleys import export

SEED = 161688
SPEC = OUT / "training.json"
WEIGHTS = OUT / "corners.npz"


def steps(p, g):
    xy = ccw(p.simplify(0.04 / g))
    for i in range(len(xy)):
        prev, x, y, nxt = xy[(i + np.arange(-1, 3)) % len(xy)]
        arm = np.array([prev - x, nxt - y])
        if mag(arm).min() * g < 0.76 or not 2 <= mag(x - y) * g <= 14:
            continue
        u = unit(y - x)
        v = u[::-1] * [1, -1]
        if (np.abs(unit(arm) @ u) > 0.14).any() or np.prod(arm @ v) >= 0:
            continue
        yield np.array([x, y] if arm[0] @ v < 0 else [y, x]), v


def sample(job):
    idx, r = job
    x = r["input"]
    g = x["metresPerPixel"]
    _, p = truth(r)
    if p.is_empty or not p.is_valid or p.geom_type != "Polygon":
        return
    runs = list(steps(p, g))
    if not runs:
        return
    rng = np.random.default_rng(SEED + idx)
    line, v = map(np.stack, zip(*(runs[i] for i in rng.permutation(len(runs))[:6]), strict=True))
    # Same small registration nuisance for both twins and both endpoints.
    line = line + rng.normal(0, 0.095, (len(line), 1, 2)) / g
    delta = v[:, None, :] * rng.uniform(0.22, 0.54, (len(line), 1, 1)) / g
    rgb = np.asarray(archive.bank.image(x))
    feat, clip = model.features(
        rgb,
        np.concatenate([line + delta, line]),
        np.concatenate([line, line - delta]),
        np.concatenate([v, v]),
        g,
    )
    mask = ~np.logical_or(*np.split(clip, 2))
    use = np.tile(mask, 2)
    if not use.any():
        return
    return np.column_stack(
        [np.full(len(feat), idx), np.arange(len(feat)) < len(line), feat.reshape(len(feat), -1)]
    )[use].astype("f4")


def sources():
    return {
        str(p): digest(p)
        for p in [
            Path(__file__),
            Path(model.__file__),
            SPLIT,
            *[
                Path(f.__code__.co_filename)
                for f in (truth, export, unit, model.sample, model.logits, ccw)
            ],
        ]
    }


def gather(group):
    if group not in ("train", "calibration"):
        raise ValueError(group)
    path = WORK / (group + ".npy")
    stamp = WORK / (group + ".json")
    if not path.exists():
        rows = archive.data(group)
        with ProcessPoolExecutor(4, initializer=old.infer.fit.data.fit.init) as pool:
            parts = pool.map(sample, enumerate(rows), chunksize=32)
            data = np.vstack([r for r in parts if r is not None])
        np.save(path, data)
        save(stamp, dict(source=sources(), file=digest(path)))
    if read(stamp) != dict(source=sources(), file=digest(path)):
        raise ValueError("Different training examples")
    a = np.load(path)
    return a[:, 2:].reshape(len(a), 2, -1), a[:, 1].astype(int), len(np.unique(a[:, 0]))


def load():
    info = read(SPEC)
    if info["source"] != sources() or digest(WEIGHTS) != info["sha"]:
        raise ValueError("Invalid weight file")
    return dict(np.load(WEIGHTS, allow_pickle=False)), info["threshold"]


def grade(s, y):
    wrong = int(np.sum(s & (y == 0)))
    return dict(
        recovered=int(np.sum(s & (y == 1))),
        wrong=wrong,
        pairs=int(sum(y)),
        limit=int(0.02 * sum(y == 0)),
    )


def fit():
    check()
    x, y, n = gather("train")
    print("train", x.shape, n)
    v, z, m = gather("calibration")
    print("validation", v.shape, m)
    model1 = HistGradientBoostingClassifier(
        max_iter=135,
        max_leaf_nodes=13,
        learning_rate=0.068,
        min_samples_leaf=38,
        l2_regularization=3.0,
        early_stopping=False,
        random_state=SEED,
    ).fit(x.reshape(len(x) * 2, -1), np.repeat(y, 2))
    w = export(model1)
    if not WEIGHTS.exists():
        np.savez_compressed(WEIGHTS, **w)
    head = dict(np.load(WEIGHTS))
    for k in w:
        np.testing.assert_array_equal(w[k], head[k])
    prob = model.classify(v, head)
    np.testing.assert_allclose(
        prob.ravel(), model1.predict_proba(v.reshape(len(v) * 2, -1))[:, 1], atol=1e-8
    )
    grid = [
        dict(t=i / 100, **grade(np.array([model.vote(p, i / 100) for p in prob]), z))
        for i in range(50, 101)
    ]
    threshold = next(r for r in grid if r["wrong"] <= r["limit"])
    ablations = {
        key: grade(test, z)
        for key, test in [
            ("outer", prob[:, 0] >= threshold["t"]),
            ("inner", prob[:, 1] >= threshold["t"]),
            ("either", prob.max(1) >= threshold["t"]),
            ("both", prob.min(1) >= 0.5),
        ]
    }
    save(
        SPEC,
        dict(
            source=sources(),
            sha=digest(WEIGHTS),
            seed=SEED,
            trainingRoofs=n,
            trainingPairs=int(sum(y)),
            validationRoofs=m,
            threshold=threshold["t"],
            calibration=threshold,
            ablations=ablations,
            grid=grid,
        ),
    )
    load()
    print(threshold, ablations)


if __name__ == "__main__":
    fit()
