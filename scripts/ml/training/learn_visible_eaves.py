"""Fit perpendicular RGB profiles on the training sheets only."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_eave_pixels as edge
from .collect_eave_shadow_join import archive, digest, read, save
from .reserve_visible_eaves import OUT, SEED, SPLIT, WORK, check

WEIGHTS = WORK / "pixels.joblib"
FIT = OUT / "fit.json"


def gather(job):
    j, x = job
    g = x["metresPerPixel"]
    rng = np.random.default_rng(j + SEED)
    rgb = np.asarray(archive.bank.image(x))
    a = np.array(x["eave"]["ring"])
    if not np.array_equal(a[0], a[-1]):
        a = np.vstack([a, a[0]])
    d = np.diff(a, axis=0)
    L = edge.norm(d)
    possible = np.where(L * g >= 2.0, L, 0.0)
    if not possible.sum():
        return None
    i = rng.choice(len(d), size=9, p=possible / possible.sum())
    t = d[i] / L[i, None]
    area = (a[:-1, 0] * d[:, 1] - a[:-1, 1] * d[:, 0]).sum()
    n = -np.sign(area) * edge.tangent(t)
    spot = a[i] + rng.uniform(0.12, 0.88, (len(i), 1)) * d[i]
    off = np.column_stack(
        [
            rng.uniform(-0.065, 0.065, len(i)),
            rng.uniform(0.27, 1.60, len(i)),
            -rng.uniform(0.27, 1.60, len(i)),
        ]
    )
    centres = (spot[:, None] + n[:, None] * off[:, :, None] / g).reshape(-1, 2)
    valid = (
        ((centres > 1.44 / g) & (centres < np.array(rgb.shape[1::-1]) - 1.44 / g))
        .all(1)
        .reshape(-1, 3)
        .all(1)
    )
    if not valid.any():
        return None
    features = edge.sections(rgb, g, centres, np.repeat(n, 3, axis=0)).reshape(len(i), 3, -1)
    return features[valid]


def collect(group):
    if group not in ("train", "calibration"):
        raise ValueError("Fitting partitions only")
    xs = archive.data(group)
    with ThreadPoolExecutor(6) as pool:
        sets = [
            v
            for v in pool.map(gather, ((j, r["input"]) for j, r in enumerate(xs)))
            if v is not None
        ]
    print(group, len(sets))
    return np.concatenate(sets), len(sets)


def load():
    if any(digest(Path(p)) != h for p, h in read(FIT)["files"].items()):
        raise ValueError("Fit mismatch")
    return joblib.load(WEIGHTS)


def main():
    check()
    if FIT.exists():
        raise ValueError("Frozen fit")
    cv2.setNumThreads(1)
    features, n = collect("train")
    estimator = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=24,
        min_samples_leaf=100,
        learning_rate=0.105,
        l2_regularization=2,
        early_stopping=False,
        random_state=SEED,
    )
    estimator.fit(features.reshape(-1, features.shape[-1]), np.tile([1, 0, 0], len(features)))
    joblib.dump(estimator, WEIGHTS, compress=2)
    val, m = collect("calibration")
    p = estimator.predict_proba(val.reshape(-1, val.shape[-1]))[:, 1].reshape(-1, 3)
    result = dict(
        seed=SEED,
        version=sklearn.__version__,
        trainingRoofs=n,
        sections=len(features),
        validationRoofs=m,
        validationSections=len(val),
        correctFirst=float((p.argmax(1) == 0).mean()),
        contrastFirst=float((val[:, :, 2].argmax(1) == 0).mean()),
    )
    print(result)
    save(
        FIT,
        dict(
            result,
            files={
                str(p): digest(p) for p in [Path(__file__), Path(edge.__file__), SPLIT, WEIGHTS]
            },
        ),
    )


if __name__ == "__main__":
    main()
