"""Aerial-only cover type check on whole small buildings. Keep it separate from attachment."""

import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import average_precision_score, roc_auc_score

from .. import roof_cover_appearance as vision
from ..roof_return_fit import tree_predict
from .reserve_contact_check import digest, read, write
from .reserve_cover_roofs import CACHE, OUT
from .survey_cover_types import meshes
from .train_lower_returns import numeric


def crops(group):
    """Sample original photo pixels from small, independently mapped building outlines."""
    path = CACHE / (group + "-chips.npz")
    stamp = digest(Path(vision.__file__))
    if path.exists():
        with np.load(path) as f:
            if str(f["version"]) == stamp:
                return f["uid"], f["x"], f["tile"]
    ids = []
    tiles = []
    features = []
    for t, folder in meshes(group).items():
        rings = []
        selected = []
        for uid, q in read(folder / (t + ".roofs.json")):
            pts = np.array(q)[:, :, :2].reshape(-1, 2)
            pts = pts * [8, -8] + [-0.5, 7999.5]
            if pts.min() < 26 or pts.max() > 7973:
                continue
            r = cv2.minAreaRect(pts.astype("f4"))
            a, b = r[1]
            area = a * b / 64
            if not 9 <= area <= 115 or min(a, b) < 15:
                continue
            if cv2.contourArea(cv2.convexHull(pts.astype("f4"))) < 0.76 * a * b:
                continue
            rings.append(cv2.boxPoints(r))
            selected.append(uid)
        if not rings:
            continue
        with rasterio.open(folder / (t + ".tif")) as f:
            if f.crs.to_epsg() != 2056 or f.res != (0.1, 0.1):
                raise ValueError(t)
            img = (
                f.read((1, 2, 3), out_shape=(3, 8000, 8000), resampling=Resampling.average)
                .transpose(1, 2, 0)
                .copy()
            )
        features.append(vision.describe(img, np.stack(rings), 0.125))
        del img
        ids.extend(selected)
        tiles.extend([t] * len(selected))
    rows = (np.array(ids), np.vstack(features), np.array(tiles))
    assert len(set(ids)) == len(ids)
    np.savez_compressed(path, uid=rows[0], x=rows[1], tile=rows[2], version=stamp)
    return rows


def target(split, uid):
    labels = read(CACHE / (split + "-roles.json"))["labels"]
    values = {"offenes gebaeude": 1, "gebäude einzelhaus": 0, "gebaeude einzelhaus": 0}
    return np.asarray([values.get(labels.get(k, "").lower(), -1) for k in uid])


def metrics(y, prob):
    use = y >= 0
    y = y[use]
    p = prob[use]
    guess = p >= 0.5
    return dict(
        n=len(y),
        open=int(y.sum()),
        found=int(y[guess].sum()),
        false=int((1 - y[guess]).sum()),
        auc=float(roc_auc_score(y, p)),
        ap=float(average_precision_score(y, p)),
    )


def material():
    return [digest(Path(m)) for m in (__file__, vision.__file__)]


def build():
    if (CACHE / "typed-draws.json").exists():
        raise ValueError("Already scored. Retain previous coefficients.")
    uid, x, t = crops("fit")
    y = target("fit", uid)
    keep = y >= 0
    print("train", sum(keep), sum(y == 1), flush=True)
    if sum(y == 1) < 20:
        raise ValueError("Not enough open structures")
    forest = ExtraTreesRegressor(
        n_estimators=128,
        random_state=311,
        max_depth=14,
        min_samples_leaf=3,
        max_features=0.6,
        n_jobs=2,
    )
    forest.fit(x[keep], y[keep], sample_weight=np.where(y[keep] == 1, 2, 1))
    weights = numeric(forest)
    path = OUT / "appearance.npz"
    np.savez_compressed(path, **weights)
    u, z, b = crops("validation")
    assert not set(uid) & set(u) and not set(t) & set(b)
    prob = tree_predict(z, weights)
    np.testing.assert_allclose(prob, forest.predict(z))
    val = metrics(target("validation", u), prob)
    print("validation", val, flush=True)
    a, w, d = crops("covers")
    assert not (set(uid) | set(u)) & set(a) and not (set(t) | set(b)) & set(d)
    write(
        CACHE / "typed-draws.json",
        dict(
            uid=list(a), tile=list(d), score=tree_predict(w, weights).tolist(), model=digest(path)
        ),
    )
    write(
        OUT / "appearance.json",
        dict(
            train=int(keep.sum()),
            open=int(y[keep].sum()),
            validation=val,
            locked=digest(CACHE / "typed-draws.json"),
            model=digest(path),
            versions=material(),
        ),
    )


def score():
    spec = read(OUT / "appearance.json")
    r = read(CACHE / "typed-draws.json")
    if (
        spec["locked"] != digest(CACHE / "typed-draws.json")
        or spec["versions"] != material()
        or spec["model"] != digest(OUT / "appearance.npz")
    ):
        raise ValueError("Changed appearance model")
    y = target("covers", r["uid"])
    report = metrics(y, np.array(r["score"]))
    print("heldout", report)
    write(OUT / "appearance-check.json", report)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if sys.argv[1:] == ["score"]:
        score()
    else:
        build()
