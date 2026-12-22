"""Learn short orthogonal eave transitions. Only development survey perimeters enter fitting."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import roof_eave_steps as model
from .check_eave_strips import footprint
from .predict_shadow_eaves import digest, image, write
from .train_eave_choice import development

WORK = Path(".run/eave-steps")


def examples(r):
    g = r["metresPerPixel"]
    seed = footprint(r["eave"])
    p = np.array(seed.simplify(0.12 / g).exterior.coords[:-1])
    dx = (np.roll(p, -1, axis=0) - p) * g
    n = np.linalg.norm(dx, axis=1)
    u = dx / np.maximum(n[:, None], 1e-5)
    last = np.roll(u, 1, axis=0)
    turns = (
        (np.abs((u * last).sum(1)) < 0.2)
        & ((last * np.roll(u, -1, axis=0)).sum(1) > 0.99)
        & (n > 0.53)
        & (n < 3.6)
        & (np.roll(n, 1) > 1.84)
        & (np.roll(n, -1) > 1.84)
    )
    normal = u[:, ::-1] * [-1, 1] * (1 if seed.exterior.is_ccw else -1)
    step = []
    for j in np.flatnonzero(turns):
        v = normal[j - 1]
        along = last[j] * np.sign(v @ u[j])
        step.append(model.Step(p[j] + dx[j] / (2 * g), along, v, n[j]))
    straight = [(p[j], u[j], normal[j], n[j]) for j in np.flatnonzero(n > 6)]
    return step, straight


def rng_for(uid):
    return np.random.default_rng(int(hashlib.sha256(uid.encode()).hexdigest()[:16], 16))


def sample_row(job):
    cv2.setNumThreads(1)
    idx, r, population = job
    g = r["metresPerPixel"]
    rng = rng_for(r["id"])
    bends, flat = examples(r)
    samples = []

    def add(pos, u, v, h, label, kind):
        samples.append((model.Step(pos, u, v, h), [idx, label, kind]))

    for s in bends:
        p, u, v, h = s.centre, s.u, s.v, s.depth
        add(p, u, v, h, 1, 0)
        for _ in range(3):
            da, db, dh = rng.uniform(-0.30, 0.30, 3)
            add(p + (u * da + v * db) / g, u, v, max(0.5, h + dh), 1, 1)
        # Contrast at a single corner or reversed return is insufficient.
        add(p, -u, v, h, 0, 2)
        for side in [-1, 1]:
            add(p + side * u * rng.uniform(0.9, 1.85) / g, u, v, h, 0, 3)
    for start, u, v, width in flat:
        h = rng.choice(population)
        centre = start + u * rng.uniform(2, width - 2) / g
        direction = u * rng.choice([-1, 1])
        for offset in (-0.5, 0, 0.5):
            add(centre + offset * h * v / g, direction, v, h, 0, 4)
    if not samples:
        return None
    steps, y = zip(*samples, strict=True)
    return model.features(image(r), g, steps), np.array(y, dtype=np.int32)


def prepare(part):
    rows = [p["input"] for p in development(part)]
    depths = np.array([s.depth for r in rows for s in examples(r)[0]])
    with ProcessPoolExecutor(4) as pool:
        data = [
            d
            for d in pool.map(
                sample_row, ((i, r, depths) for i, r in enumerate(rows)), chunksize=32
            )
            if d is not None
        ]
    x, t = (np.vstack(k) for k in zip(*data, strict=True))
    if not np.isfinite(x).all():
        raise ValueError("non-finite features")
    meta = dict(
        roofs=len(rows),
        used=len(data),
        trueBends=len(depths),
        examples=len(x),
        positive=int(t[:, 1].sum()),
    )
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(WORK / (part + ".npz"), x=x, t=t)
    write(WORK / (part + ".json"), meta)
    print(part, meta, flush=True)


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .predict_shadow_eaves import read
    from .train_interior_valleys import export

    with np.load(WORK / "train.npz") as tr, np.load(WORK / "validation.npz") as val:
        x, t, y, z = tr["x"], tr["t"], val["x"], val["t"]
    clf = HistGradientBoostingClassifier(
        max_iter=136,
        max_leaf_nodes=16,
        max_depth=6,
        learning_rate=0.085,
        l2_regularization=3,
        min_samples_leaf=26,
        early_stopping=False,
        random_state=272,
    )
    clf.fit(x, t[:, 1], sample_weight=np.where(t[:, 1] > 0, 4.0, 1.0))
    arrays = export(clf)
    scores = np.concatenate([model.probability(q, arrays) for q in np.array_split(y, 10)])
    np.testing.assert_allclose(clf.predict_proba(y)[:, 1], scores, rtol=1e-8, atol=1e-10)
    stats = {}
    for cutoff in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975):
        hits = [int(((scores >= cutoff) & (z[:, 2] == k)).sum()) for k in range(5)]
        print(cutoff, hits, flush=True)
        stats[str(cutoff)] = hits
    path = WORK / (model.VERSION + ".npz")
    np.savez_compressed(path, **arrays)
    write(
        path.with_suffix(".json"),
        dict(
            version=model.VERSION,
            weights=digest(path),
            reviewOnly=True,
            train=read(WORK / "train.json"),
            validation=read(WORK / "validation.json"),
            validationHits=stats,
        ),
    )


if __name__ == "__main__":
    from .eave_choice_samples import load

    load()
    for part in ("train", "validation"):
        prepare(part)
    fit()
