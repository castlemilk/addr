"""Fit a corner repair score using intact surveyed corners and paired masks on development buildings."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from shapely import Polygon
from sklearn.ensemble import ExtraTreesClassifier

from .. import roof_connected_corners as local
from . import inputs_connected_eaves as first
from .reserve_connected_eaves import OUT, SEED, WORK, archive, check, data, digest, read, save

WEIGHTS = WORK / "angle.joblib"
FIT = OUT / "angle.json"


def nick(p, g, seed):
    a = np.asarray(p.exterior.coords[:-1])
    rng = np.random.default_rng(seed + SEED)
    for idx in rng.permutation(len(a))[:8]:
        v = np.roll(a, -idx, axis=0)
        u = (v[[1, -1]] - v[0]) * g
        lengths = np.linalg.norm(u, axis=1)
        if lengths.min() < 1.8 or abs(np.prod(u, 0).sum() / lengths.prod()) > 0.12:
            continue
        dist = np.minimum(rng.uniform(0.5, 2.4, 2), 0.39 * lengths)
        mode = rng.integers(3)
        if mode == 0:
            dist[rng.integers(2)] = rng.uniform(0.21, 0.55)
        sides = u * (dist / (lengths * g))[:, None]
        steps = int(rng.integers(2, 9))
        w = np.linspace(0, 1, steps + 1)
        t = np.stack([1 - w, w], 1)
        if mode == 0:
            t = np.asarray([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        elif mode == 1:
            t[1:-1] = np.clip(t[1:-1] + rng.normal(0, 0.093, (steps - 1, 2)), 0, 1)
        else:
            t = t**1.25
        fragment = v[0] + t @ sides
        q = Polygon(np.vstack([v[1:], fragment[::-1]]))
        if q.is_valid and (q - p).area * g * g < 0.001 and q.hausdorff_distance(p) * g > 0.20:
            return q


def example(job):
    i, r = job
    x = r["input"]
    y = Polygon(x["eave"]["ring"], x["eave"]["holes"])
    g = x["metresPerPixel"]
    if y.is_empty or not y.is_valid or y.interiors:
        return []
    a, _ = local.net.axis(y)
    if y.area / np.prod(np.ptp(local.ring(y, a), axis=0)) < 0.73:
        return []
    rgb = np.array(archive.bank.image(x))
    rows = []
    for k, p in [("intact", y), ("clipped", nick(y, g, i))]:
        if p is None:
            continue
        for q, v in local.feature_rows(p, rgb, g):
            added = q - p
            right = (added & y).area >= 0.65 * added.area and (y - q).area < (y - p).area
            rows.append((x["id"], k, v, int(right)))
    return rows


def gather(group, pool):
    if group not in ("train", "calibration"):
        raise ValueError("Development only")
    records = data(group)
    used = np.random.default_rng(SEED).permutation(len(records))[:4000].tolist()
    train = [
        v
        for items in pool.map(example, [(j, records[j]) for j in used], chunksize=20)
        for v in items
    ]
    print(group, len(used), len(train), sum(z[-1] for z in train))
    return train, used


def main():
    check()
    if FIT.exists():
        raise FileExistsError(FIT)
    with ProcessPoolExecutor(5, initializer=first.initialize) as pool:
        train, a = gather("train", pool)
        evaluation, b = gather("calibration", pool)
    forest = ExtraTreesClassifier(
        n_estimators=140, random_state=SEED, min_samples_leaf=2, n_jobs=2
    )
    forest.fit(np.stack([z[2] for z in train]), [z[3] for z in train])
    forest.n_jobs = 1
    prob = forest.predict_proba(np.stack([z[2] for z in evaluation]))[:, 1]
    sweep = []
    for cutoff in np.arange(50, 103, 2) / 100:
        hits = [z for z, value in zip(evaluation, prob, strict=True) if value >= cutoff]
        sweep.append(
            dict(
                value=cutoff,
                good=sum(z[-1] for z in hits),
                wrong=sum(1 - z[-1] for z in hits),
                intact=sum(z[1] == "intact" for z in hits),
            )
        )
    best = max((z for z in sweep if z["wrong"] == 0), key=lambda z: z["good"])
    joblib.dump(forest, WEIGHTS, compress=2)
    print(best)
    save(
        FIT,
        dict(
            train=a,
            calibration=b,
            offers=len(train),
            tested=len(evaluation),
            best=best,
            sweep=sweep,
            files={
                str(f): digest(f)
                for f in [WEIGHTS, Path(__file__), Path(local.__file__), first.META]
            },
        ),
    )


def model():
    cfg = read(FIT)
    for f, h in cfg["files"].items():
        if digest(Path(f)) != h:
            raise ValueError(f)
    return joblib.load(WEIGHTS), cfg["best"]["value"]


if __name__ == "__main__":
    main()
