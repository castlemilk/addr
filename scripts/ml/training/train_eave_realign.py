"""Learn visible eaves and the boundary of a lower roof on independent surveyed surfaces."""

from pathlib import Path

import cv2
import joblib
import numpy as np
from shapely import Polygon
from shapely.geometry import shape
from shapely.geometry.polygon import orient
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .. import roof_level_profiles as vision
from .reserve_eave_realign import OUT, SEED, SPLIT, WORK, archive, check, data, digest, read, save

WEIGHTS = WORK / "profiles.joblib"
META = OUT / "profiles.json"


def locations(y, g, rng, count):
    if y.is_empty or y.geom_type != "Polygon" or not y.is_valid:
        return None
    a = np.array(orient(y.simplify(0.07 / g)).exterior.coords)
    d = np.diff(a, axis=0)
    lengths = vision.norm(d)
    good = np.where(lengths * g >= 1.7, lengths, 0)
    if not good.sum():
        return None
    k = rng.choice(len(d), count, p=good / good.sum())
    t = d[k] / lengths[k, None]
    return a[k] + rng.uniform(0.13, 0.87, (count, 1)) * d[k], np.column_stack([t[:, 1], -t[:, 0]])


def gather(group):
    if group not in ("train", "calibration"):
        raise ValueError("Fit partitions only")
    batches = []
    codes = []
    levels = 0
    for j, item in enumerate(data(group)):
        if j % 1500 == 0:
            print(group, j)
        x, y = item["input"], item["reference"]
        g = x["metresPerPixel"]
        rng = np.random.default_rng(SEED + j + 100000 * (group != "train"))
        poly = Polygon(x["eave"]["ring"], x["eave"]["holes"])
        if not poly.is_valid or poly.is_empty:
            continue
        ordinary = locations(poly, g, rng, 10)
        if ordinary is None:
            continue
        c, n = ordinary
        types = np.ones(len(c), dtype=int)
        if y["levelCount"] > 1:
            top = shape(y["levels"][0]["outline"])
            extra = locations(top, g, rng, 54)
            if extra is not None:
                from shapely import contains_xy

                a, b = extra
                # Upper roof to lower roof, with the exterior still inside the surveyed union.
                ok = (
                    contains_xy(poly, *(a + 0.65 / g * b).T)
                    & contains_xy(top, *(a - 0.4 / g * b).T)
                    & ~contains_xy(top, *(a + 0.65 / g * b).T)
                )
                if ok.any():
                    ii = np.flatnonzero(ok)[:12]
                    c = np.vstack([c, a[ii]])
                    n = np.vstack([n, b[ii]])
                    types = np.r_[types, np.full(len(ii), 2, dtype=int)]
                    levels += 1
        rgb = np.asarray(archive.bank.image(x))
        offsets = np.column_stack(
            [
                rng.uniform(-0.10, 0.10, len(c)),
                rng.uniform(0.37, 2.35, len(c)),
                rng.uniform(-2.35, -0.37, len(c)),
            ]
        )
        pos = (c[:, None, :] + offsets[:, :, None] * n[:, None, :] / g).reshape(-1, 2)
        normal = np.repeat(n, 3, axis=0)
        valid = ((pos > 2.6 / g) & (pos < np.array(rgb.shape[1::-1]) - 2.6 / g)).all(1)
        groups = valid.reshape(-1, 3).all(1)
        if not groups.any():
            continue
        use = np.repeat(groups, 3)
        vec = vision.features(rgb, g, pos[use], normal[use])
        batches.append((vec, types[groups]))
        codes.append(x["id"])
    return (
        np.vstack([t[0] for t in batches]),
        np.concatenate([t[1] for t in batches]),
        len(codes),
        levels,
    )


def load():
    if any(digest(Path(k)) != v for k, v in read(META)["files"].items()):
        raise ValueError("Changed profile model")
    return joblib.load(WEIGHTS)


def main():
    check()
    if META.exists():
        raise ValueError("Locked weights")
    cv2.setNumThreads(1)
    X, y, count, levels = gather("train")
    val, z, m, lower = gather("calibration")
    models = []
    info = {}
    for k in ("eave", "step"):
        model = HistGradientBoostingClassifier(
            max_iter=96,
            max_leaf_nodes=20,
            learning_rate=0.12,
            min_samples_leaf=60,
            l2_regularization=3,
            early_stopping=False,
            random_state=SEED,
        )
        if k == "eave":
            model.fit(
                X,
                np.tile([1, 0, 0], len(y)),
                sample_weight=np.repeat(np.where(y == 2, 1.7, 1.0), 3),
            )
            values = model.predict_proba(val)[:, 1].reshape(-1, 3)
            info["first"] = float((values.argmax(1) == 0).mean())
            info["contrast"] = float((val[:, 2].reshape(-1, 3).argmax(1) == 0).mean())
            info["firstStep"] = float((values[z == 2].argmax(1) == 0).mean())
        else:
            model.fit(X[::3], y == 2, sample_weight=np.where(y == 2, 6.0, 1.0))
            probs = model.predict_proba(val[::3])[:, 1]
            info["stepAuc"] = float(roc_auc_score(z == 2, probs))
        print(k, info)
        models.append(model)
    joblib.dump(models, WEIGHTS, compress=3)
    save(
        META,
        dict(
            train=count,
            examples=len(y),
            withSteps=levels,
            calibration=m,
            calSteps=lower,
            positions=len(z),
            metrics=info,
            files={
                str(p): digest(p)
                for p in [
                    Path(__file__),
                    Path(vision.__file__),
                    Path(vision.sections.__code__.co_filename),
                    WEIGHTS,
                    SPLIT,
                ]
            },
        ),
    )


if __name__ == "__main__":
    main()
