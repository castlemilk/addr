"""Train on unrelated photos with clipped corners and intact angled eaves."""

from pathlib import Path

import cv2
import joblib
import numpy as np
from shapely import Polygon
from shapely.geometry.polygon import orient
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_eave_intersections as edges
from . import learn_visible_eaves as pixels
from . import reserve_corner_visible_eaves as seal
from .collect_eave_shadow_join import archive, digest, read, save
from .reserve_visible_eaves import OUT, SEED, WORK

FIT = OUT / "corner-fit.json"
MODEL = WORK / "corner.joblib"


def erase(y, g, seed):
    a = np.array(orient(y).exterior.coords)[:-1]
    rng = np.random.default_rng(seed)
    for i in rng.permutation(len(a)):
        x = np.roll(a, -i, axis=0)
        d = x[[0, 0]] - x[[-1, 1]]
        sizes = edges.norm(d) * g
        if min(sizes) < 2.6:
            continue
        d = d * g / sizes[:, None]
        if edges.cross(d[1], d[0]) < 0.93:
            continue
        lengths = rng.uniform(0.75, np.minimum(4.9, sizes * 0.48))
        points = x[0] - d * lengths[:, None] / g
        k = rng.choice([0, 0, 0, 1, 2, 3])
        mid = x[0] - rng.uniform(0.10, 0.90, (k, 2)) * d.sum(0) * lengths.mean() * 0.64 / g
        ends = points + rng.normal(size=(2, 2)) * rng.uniform(0.03, 0.16) / g
        p = Polygon(np.vstack([ends[0], mid, ends[1], x[1:]]), y.interiors)
        if p.is_valid and (y - p).area > 0.35 / (g * g) and p.area > 0.72 * y.area:
            return p
    return y


def samples(group, n, pixel, seed):
    if group not in ("train", "calibration"):
        raise ValueError("Training split required")
    rows = archive.data(group)
    out = []
    used = 0
    for i, j in enumerate(np.random.default_rng(seed).permutation(len(rows))[:n]):
        if i % 500 == 0:
            print(group, i)
        x = rows[j]["input"]
        y = Polygon(x["eave"]["ring"], x["eave"]["holes"])
        if not y.is_valid or y.is_empty:
            continue
        g = x["metresPerPixel"]
        rgb = None
        for tag, p in [("clean", y), ("damaged", erase(y, g, i + seed))]:
            proposals = [c for c in edges.corners(p, g) if not c.stats[14]]
            if not proposals:
                continue
            if rgb is None:
                rgb = np.asarray(archive.bank.image(x))
            feat = edges.features(proposals, rgb, g, pixel)
            support = [c.patch.intersection(y).area / c.patch.area for c in proposals]
            out.append((tag, feat, support))
        used += 1
    return out, used


def load():
    f = read(FIT)
    if any(digest(Path(p)) != expected for p, expected in f["files"].items()):
        raise ValueError("Corner model drift")
    return joblib.load(MODEL), f["threshold"]


def main():
    if FIT.exists() or read(seal.LOCK) != seal.roster():
        raise ValueError("Wrong inputs")
    cv2.setNumThreads(1)
    pix = pixels.load()
    train, n = samples("train", 4100, pix, SEED + 41100)
    cal, m = samples("calibration", 900, pix, SEED + 53100)
    X = np.vstack([a for _, a, _ in train])
    y = np.concatenate([b for _, _, b in train])
    print(n, m, X.shape, (y < 0.65).sum())
    model = ExtraTreesRegressor(
        n_estimators=90, min_samples_leaf=4, max_depth=14, n_jobs=3, random_state=SEED
    )
    model.fit(X, y)
    model.n_jobs = 1
    scores = iter(model.predict(np.vstack([v for _, v, _ in cal])))
    cases = []
    for tag, _, b in cal:
        rating = [float(next(scores)) for _ in b]
        j = int(np.argmax(rating))
        cases.append((tag, rating[j], b[j]))
    runs = []
    for threshold in [0.65, 0.75, 0.85, 0.90, 0.94, 0.97, 0.98, 0.99, 0.995, 0.999, 1.01]:
        selected = [(tag, v) for tag, s, v in cases if s >= threshold]
        runs.append(
            dict(
                threshold=threshold,
                supported=sum(v >= 0.65 for _, v in selected),
                bad=sum(v < 0.65 for _, v in selected),
                intact=sum(tag == "clean" for tag, _ in selected),
            )
        )
    best = max(runs, key=lambda row: row["supported"] - 20 * row["bad"] - 100 * row["intact"])
    print(best)
    joblib.dump(model, MODEL, compress=3)
    save(
        FIT,
        dict(
            n=n,
            m=m,
            candidates=len(y),
            negative=int((y < 0.65).sum()),
            runs=runs,
            threshold=best["threshold"],
            files={
                str(p): digest(p)
                for p in [MODEL, Path(edges.__file__), Path(__file__), seal.LOCK, pixels.FIT]
            },
        ),
    )


if __name__ == "__main__":
    main()
