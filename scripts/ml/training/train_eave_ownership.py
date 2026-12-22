"""Fit an aerial discriminator on a separately reserved survey. Never use a local edit as a feature."""

import hashlib
import inspect
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon, union_all
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_eave_ownership as model
from ..roof_interior_valleys import logits
from . import maps_eave_ownership as maps
from .reserve_eave_ownership import OUT, PARENT, WORK, bank, digest, read, save
from .train_stepped_eaves import export, losses, manifest

SEED = 616170


def problems(p, g, seed):
    """Keep the image and labels fixed. Move one short return or hide a corner."""
    yield "intact", p
    for kind, q in losses(p, g, seed):
        if kind == "corner":
            yield kind, q
    x = np.asarray(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        x = x[::-1]
    rng = np.random.default_rng(seed + SEED)
    starts = [i for i in rng.permutation(len(x))]
    # Prefer short sides of existing wings. Alternate inward and outward errors.
    for i in sorted(
        starts, key=lambda j: np.linalg.norm(x[(j + 2) % len(x)] - x[(j + 1) % len(x)]) > 8 / g
    ):
        q = np.roll(x, -i, axis=0)
        a, b, c, d = q[:4]
        if not 1.2 < np.linalg.norm(b - c) * g < 13:
            continue
        u = model.unit(c - b)
        s = model.unit(b - a)
        v = model.unit(d - c)
        if max(abs(u @ s), abs(u @ v)) > 0.34:
            continue
        shift = np.array([u[1], -u[0]]) * rng.uniform(0.72, 2.9) / g * rng.choice([-1, 1])
        h = model.corner(b + shift, u, b, s)
        j = model.corner(c + shift, u, c, v)
        if min((h - a) @ s, (d - j) @ v, (j - h) @ u) * g < 0.72:
            continue
        damaged = Polygon([a, h, j, *q[3:]])
        if (
            not damaged.is_valid
            or not 0.76 < damaged.area / p.area < 1.24
            or not 1.6 < abs(p.area - damaged.area) * g * g < 35
        ):
            continue
        yield "short" if p.area > damaged.area else "long", damaged
        break


def signature():
    return hashlib.sha256(
        "".join(
            inspect.getsource(f)
            for f in [
                model.edits,
                model.strengths,
                model.encode,
                model.probes,
                model.path_samples,
                model.corner,
                problems,
                example,
            ]
        ).encode()
    ).hexdigest()


def init():
    cv2.setNumThreads(1)


def example(job):
    idx, row, entries = job
    t, low, rgb, g, seed = bank.survey(row)
    peers = maps.shapes(entries)
    near = union_all(peers) if peers else None
    out = []
    for kind, p in problems(t, g, seed):
        opts = model.edits(p, rgb, g)
        x = model.encode(rgb, g, opts)
        miss = t.difference(p)
        extra = p.difference(t)
        total = (miss.area + extra.area) * g * g
        labels = []
        for z in opts:
            added = z.shape.difference(p)
            removed = p.difference(z.shape)
            right = (added.intersection(miss).area + removed.intersection(extra).area) * g * g
            ownership = added.intersection(near).area * g * g if near is not None else 0.0
            level = added.intersection(low).area * g * g if low is not None else 0.0
            labels.append([right / z.size, right / max(0.00001, total), ownership, level, z.size])
        out.append(([idx, kind, len(opts)], x, np.array(labels)))
    return out


def dataset(k):
    rows = bank.roster(k)
    if manifest(rows) != read(PARENT / "splits.json")[k]:
        raise ValueError("Cohort changed")
    near = maps.peers()
    jobs = ((i, row, near[row["input"]["id"]]) for i, (_, row) in enumerate(rows))
    keys = []
    X = []
    Y = []
    with ProcessPoolExecutor(5, initializer=init) as pool:
        for i, items in enumerate(pool.map(example, jobs, chunksize=9)):
            for key, x, y in items:
                keys.append(key)
                if len(y):
                    X.append(x)
                    Y.append(y)
            if i % 1000 == 999:
                print(k, i + 1, flush=True)
    file = WORK / (k + ".npz")
    np.savez(
        file,
        x=np.vstack(X),
        y=np.vstack(Y),
        keys=keys,
        signature=signature(),
        source=digest(OUT / "map-inputs.json"),
    )


def load(k):
    with np.load(WORK / (k + ".npz")) as z:
        if z["signature"].item() != signature() or z["source"].item() != digest(
            OUT / "map-inputs.json"
        ):
            raise ValueError("Stale features")
        return z["x"], z["y"], z["keys"]


def fit():
    x, y, keys = load("train")
    target = (y[:, 0] > 0.85) & (y[:, 1] > 0.72) & (y[:, 2] < 0.01) & (y[:, 3] < 0.05)
    weights = np.where(target, 2.0, np.where((y[:, 2] > 0.01) | (y[:, 3] > 0.05), 3.0, 1.0))
    clf = HistGradientBoostingClassifier(
        max_iter=140,
        learning_rate=0.08,
        max_leaf_nodes=19,
        min_samples_leaf=50,
        random_state=SEED,
        l2_regularization=2.0,
        early_stopping=False,
    )
    clf.fit(x, target.astype(int), sample_weight=weights)
    tree = export(clf)
    file = OUT / "support.npz"
    if not file.exists():
        np.savez_compressed(file, **tree)
    heads = dict(np.load(file))
    np.testing.assert_allclose(logits(x[::67], heads), clf.decision_function(x[::67]), atol=1e-8)
    for k in heads:
        np.testing.assert_array_equal(heads[k], tree[k])
    indices = np.repeat(keys[:, 0], keys[:, 2].astype(int))
    rec = dict(
        features=signature(),
        trainer=digest(Path(__file__)),
        sha=digest(file),
        seed=SEED,
        n=len(x),
        roofs=len(set(indices)),
        positive=int(target.sum()),
        sources=len(set(indices[target])),
        wrongBuilding=int((y[:, 2] > 0.01).sum()),
        otherLevel=int((y[:, 3] > 0.05).sum()),
        dimensions=x.shape[1],
    )
    print(rec, flush=True)
    save(OUT / "support.json", rec)


if __name__ == "__main__":
    dataset("train")
    fit()
    dataset("calibration")
