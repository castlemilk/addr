"""Fit directed step, edge and continuation evidence on the development meshes only."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_eave_height as model
from .. import roof_eave_layers as geom
from .reserve_eave_height import OUT, SPLIT, WORK, bank, data, digest, read, save
from .train_interior_valleys import export

SEED = 161233
NAMES = ("step", "rim", "inside")


def source():
    return {
        str(f.name): digest(f)
        for f in [
            Path(__file__),
            Path(model.__file__),
            Path(geom.__file__),
            Path(model.logits.__code__.co_filename),
            Path(export.__code__.co_filename),
            SPLIT,
        ]
    }


@lru_cache(4)
def answers(f):
    return read(f)


def elevation(mesh, points):
    """Highest surveyed triangle at each XY sample. Parallel walls have no area."""
    tri = np.asarray(mesh, dtype=float)
    a = tri[:, 0]
    u, v = tri[:, 1] - a, tri[:, 2] - a
    det = u[:, 0] * v[:, 1] - v[:, 0] * u[:, 1]
    keep = abs(det) > 1e-7
    if not keep.any():
        return np.full(points.shape[:-1], np.nan)
    a, u, v, det = a[keep], u[keep], v[keep], det[keep]
    d = points.reshape(-1, 1, 2) - a[None, :, :2]
    x = (d[:, :, 0] * v[:, 1] - d[:, :, 1] * v[:, 0]) / det
    y = (d[:, :, 1] * u[:, 0] - d[:, :, 0] * u[:, 1]) / det
    inside = (x >= -1e-6) & (y >= -1e-6) & (x + y <= 1.000001)
    z = np.where(inside, a[:, 2] + x * u[:, 2] + y * v[:, 2], -np.inf).max(1)
    z[~np.isfinite(z)] = np.nan
    return z.reshape(points.shape[:-1])


def categories(entry, xy, g):
    # Estimate the height jump back at the join, removing the slope of each plane.
    pts, v = model.rays(xy, g)
    sample = (
        pts[:, 1::3, None, :]
        + v[:, None, None, :] * np.array([-0.72, -0.24, 0.24, 0.72])[None, None, :, None]
    )
    p = (sample - np.asarray(entry["pixelOrigin"])) * [g, -g]
    z = elevation(entry["mesh"], p)
    valid = np.isfinite(z)
    jump = (1.5 * z[:, :, 1] - 0.5 * z[:, :, 0]) - (1.5 * z[:, :, 2] - 0.5 * z[:, :, 3])
    surface = valid.all(2).sum(1) >= 4
    down = (jump > 0.48).sum(1) >= 4
    flat = (abs(jump) < 0.20).sum(1) >= 4
    edge = (valid[:, :, 1] & ~valid[:, :, 2]).sum(1) >= 4
    out = (~valid[:, :, 1] & ~valid[:, :, 2]).sum(1) >= 4
    return np.select([down, flat, edge, out, surface], [1, 0, 2, 3, 4], default=-1)


def examples(job):
    idx, r = job
    g = r["metresPerPixel"]
    p = Polygon(r["eave"]["ring"])
    if not p.is_valid or len(p.exterior.coords) > 60:
        return None
    entry = answers(Path(r["image"]["path"]).parent / "answers.json")[r["id"]]
    if len(entry["mesh"]) > 150:
        return None
    im = np.asarray(bank.image(r))
    seed = np.random.default_rng(SEED + idx)
    sections = geom.splits(p, g)
    edges = [[s.arc[0], s.arc[-1]] for s in sections]
    n = len(edges)
    # Draw the same profiles at the rim and on each side of it. Interior
    # transects frequently cross dark fascia, panels, and cast shadows.
    x = geom.ccw(p)
    for i in seed.permutation(len(x)):
        a, b = x[[i, (i + 1) % len(x)]]
        w = geom.mag(b - a) * g
        if w < 2:
            continue
        u = geom.unit(b - a)
        v = u[::-1] * [1, -1]
        trim = seed.uniform(0.04, 0.24)
        beam = np.stack([a + (b - a) * trim, b - (b - a) * trim])
        for offset in [0.0, -seed.uniform(0.8, 3.7), seed.uniform(0.8, 2.4)]:
            edges.append(beam + v * offset / g)
        if len(edges) >= n + 9:
            break
    if not edges:
        return None
    arc = np.array(edges)
    labels = categories(entry, arc, g)
    feats = model.signals(im, arc, g)
    return np.column_stack(
        [np.full(len(arc), idx), np.arange(len(arc)) < n, labels, feats]
    ).astype("f4")


def init():
    cv2.setNumThreads(1)


def collect(part):
    if part not in ("train", "calibration"):
        raise ValueError("Training data only")
    roster = data(part)
    path = WORK / (part + ".npy")
    tag = OUT / (part + ".json")
    files = {Path(s["input"]["image"]["path"]).parent / "answers.json" for s in roster}
    seals = {str(f): digest(f) for f in sorted(files)}
    if not path.exists():
        values = []
        with ProcessPoolExecutor(4, initializer=init) as pool:
            for j, res in enumerate(
                pool.map(examples, enumerate(s["input"] for s in roster), chunksize=16)
            ):
                if res is not None:
                    values.append(res)
                if j % 1500 == 1499:
                    print(part, j + 1, flush=True)
        np.save(path, np.vstack(values))
    table = np.load(path)
    save(
        tag,
        dict(
            source=source(),
            files=seals,
            roster=len(roster),
            n=len(table),
            sha=digest(path),
            buildings=len(set(table[:, 0])),
            counts={str(i): int(sum(table[:, 2] == i)) for i in range(-1, 5)},
        ),
    )
    print(part, read(tag)["counts"], flush=True)
    return table


def task(z, name):
    y = z[:, 2].astype(int)
    flag = (y >= 0) & (y < 4)
    if name == "step":
        flag = (y == 0) | (y == 1)
        target = y == 1
    elif name == "rim":
        target = y == 2
    else:
        target = (y == 0) | (y == 1)
    return z[flag, 3:], target[flag], z[flag, 0], z[flag, 1].astype(bool)


def train():
    a = collect("train")
    b = collect("calibration")
    records = {}
    for name in NAMES:
        x, y, ids, candidate = task(a, name)
        v, t, idx, seen = task(b, name)
        clf = HistGradientBoostingClassifier(
            max_iter=115,
            learning_rate=0.08,
            max_leaf_nodes=15,
            min_samples_leaf=19,
            l2_regularization=3,
            random_state=SEED,
            early_stopping=False,
        )
        factor = np.where(y, 3.0, 1.0) if name == "step" else np.ones(len(y))
        clf.fit(x, y.astype(int), sample_weight=factor * np.where(candidate, 1.8, 1.0))
        weights = export(clf)
        path = OUT / (name + ".npz")
        if not path.exists():
            np.savez_compressed(path, **weights)
        frozen = dict(np.load(path))
        for k in weights:
            np.testing.assert_array_equal(weights[k], frozen[k])
        q = model.expit(model.logits(v, frozen))
        np.testing.assert_allclose(q, clf.predict_proba(v)[:, 1], atol=1e-8)

        def metrics(keep, t=t, q=q):
            return dict(
                n=int(keep.sum()),
                positive=int(t[keep].sum()),
                thresholds={
                    str(h): [int(((q >= h) & t & keep).sum()), int(((q >= h) & ~t & keep).sum())]
                    for h in (0.1, 0.25, 0.40, 0.55, 0.70, 0.8, 0.9, 0.95, 0.98)
                },
            )

        records[name] = dict(
            sha=digest(path),
            train=len(y),
            positive=int(y.sum()),
            positiveBuildings=len(set(ids[y])),
            general=metrics(np.ones(len(t), bool)),
            seams=metrics(seen),
        )
        print(name, records[name]["seams"], flush=True)
    save(OUT / "weights.json", dict(tasks=records, source=source(), seed=SEED))


def load():
    meta = read(OUT / "weights.json")
    if meta["source"] != source():
        raise ValueError("Different model")
    result = {}
    for name, spec in meta["tasks"].items():
        f = OUT / (name + ".npz")
        if digest(f) != spec["sha"]:
            raise ValueError("Changed weights")
        result[name] = dict(np.load(f))
    return result


if __name__ == "__main__":
    train()
