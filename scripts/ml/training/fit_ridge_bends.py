"""Fit ridge bearing changes from survey joints and controlled deformations of separate native roofs."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .. import roof_ridge_bend as ridge
from . import bend_valley_development as dev
from .train_fold_retrace import save_arrays
from .train_valley_branches import export

WORK = dev.WORK


def sample(roof):
    g = roof["g"]
    origin = np.asarray(roof["origin"])
    refs = np.asarray(roof["ref"]["ridge"]).reshape(-1, 2, 2) - origin
    picture = np.array(Image.open(WORK / "training-photos" / (roof["id"] + ".png")).convert("RGB"))
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(roof["id"].encode()).digest()[:8], "big")
    )
    pairs = []
    for i, a in enumerate(refs):
        for b in refs[:i]:
            d = np.linalg.norm(a[:, None] - b, axis=2)
            j, k = np.unravel_index(d.argmin(), d.shape)
            if d[j, k] * g > 0.34:
                continue
            mid = (a[j] + b[k]) / 2
            legs = np.array([a[1 - j] - mid, b[1 - k] - mid])
            arm = np.linalg.norm(legs, axis=1)
            if min(arm) * g < 1.5 or max(arm) / min(arm) > 4:
                continue
            # Native survey bends can extend far beyond a short wing. Both
            # local arm tangents are labelled in the four metres around the joint.
            p = mid + legs * np.minimum(1, 4.0 / (arm * g))[:, None]
            delta = p[1] - p[0]
            length = np.linalg.norm(delta) * g
            if not 3.5 <= length <= 15:
                continue
            t, n = ridge.axes(p)
            mid = (a[j] + b[k]) / 2
            f = (mid - p[0]) @ t * g / length
            h = (mid - p[0]) @ n * g
            if 0.28 <= f <= 0.72 and 0.18 <= abs(h) <= min(1.21, 0.15 * length):
                pairs.append((p, mid, None, "survey bend"))
    indices = [i for i, p in enumerate(refs) if 3.5 <= np.linalg.norm(p[1] - p[0]) * g <= 15]
    if indices:
        p = refs[rng.choice(indices)].copy()
        if rng.random() < 0.5:
            p = p[::-1].copy()
        t, n = ridge.axes(p)
        length = np.linalg.norm(p[1] - p[0])
        f = rng.uniform(0.32, 0.68)
        d = rng.choice([-1, 1]) * rng.uniform(0.23, min(1.15, length * g * 0.13))
        true = p[0] + (p[1] - p[0]) * f + n * d / g
        # Modest registration errors make the model insensitive to perfect survey endpoints.
        ends = p + rng.uniform(-0.13, 0.13, (2, 2)) / g
        pairs.append((ends, true, (p[0], t, n, length, f, d / g), "warped native"))
        pairs.append((ends, None, None, "straight control"))
    out = []
    for p, true, warp, kind in pairs:
        vertex, uv, x = ridge.features(picture, p, g, warp)
        if not len(x):
            continue
        if true is None:
            y = np.zeros(len(x))
        else:
            t, n = ridge.axes(p)
            error = (vertex - true) * g
            y = np.exp(-0.5 * ((error @ n / 0.21) ** 2 + (error @ t / 0.65) ** 2))
        out.append((x.astype("f4"), y.astype("f4"), uv.astype("f4"), kind))
    return out


def prepare():
    groups = dev.split()
    files = {}
    for name, rows in groups.items():
        dest = WORK / ("bend-features-" + name + ".npz")
        signature = dev.model.DIGEST(ridge.__file__) + dev.model.DIGEST(__file__)
        if dest.exists():
            with np.load(dest) as old:
                if str(old["signature"]) == signature:
                    continue
        with ProcessPoolExecutor(7, initializer=dev.roster.init) as pool:
            groups_ = [s for batch in pool.map(sample, rows, chunksize=5) for s in batch]
        x, y, uv, kind = zip(*groups_, strict=True)
        files[name] = dict(
            x=np.vstack(x),
            y=np.concatenate(y),
            uv=np.vstack(uv),
            size=np.array([len(s) for s in x]),
            kind=np.array(kind),
            signature=signature,
        )
        save_arrays(dest, **files[name])
        print(name, len(rows), "roofs", np.unique(kind, return_counts=True), flush=True)


def fit():
    with np.load(WORK / "bend-features-train.npz") as d:
        model = HistGradientBoostingRegressor(
            max_iter=115,
            learning_rate=0.08,
            max_leaf_nodes=17,
            min_samples_leaf=65,
            l2_regularization=4,
            random_state=42,
            early_stopping=False,
        )
        weights = np.repeat(
            [
                3 if k == "survey bend" else 0.52 if k == "straight control" else 1
                for k in d["kind"]
            ],
            d["size"],
        )
        with threadpool_limits(1):
            model.fit(d["x"], d["y"], sample_weight=weights)
    save_arrays(WORK / "bend-head.npz", **export(model))
    with np.load(WORK / "bend-features-calibration.npz") as d:
        with threadpool_limits(1):
            pred = model.predict(d["x"])
        results = []
        off = 0
        for n, k in zip(d["size"], d["kind"], strict=True):
            j = np.argmax(pred[off : off + n]) + off
            results.append((str(k), float(pred[j]), float(d["y"][j])))
            off += n
        ctr = [p for k, p, _ in results if k == "straight control"]
        # The final release also requires a photographed wing with a gable and a valley junction.
        threshold = float(np.quantile(ctr, 0.93))
        stats = {
            k: dict(
                n=len(rs),
                passed=sum(p >= threshold for _, p, _ in rs),
                localised=sum(p >= threshold and y >= 0.40 for _, p, y in rs),
            )
            for k in sorted(set(d["kind"]))
            if (rs := [r for r in results if r[0] == k])
        }
        print("calibrated ridge", threshold, stats, flush=True)
        (WORK / "bend-head.json").write_text(
            json.dumps(dict(threshold=threshold, calibration=stats), indent=2)
        )


def fit_cap():
    with np.load(WORK / "bend-features-train.npz") as f:
        d = dict(f)
        grids = np.cumsum(np.r_[0, d["size"]])
        opt = []
        for weights in (
            [1, 1, 1, 1],
            [0, 1, 1, 0],
            [1, 2, 1, 0],
            [0, 2, 1, 1],
            [0, 1, 2, 1],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
        ):
            w = np.asarray(weights) / sum(weights)
            score = 0.0
            for k, a, b in zip(d["kind"], grids[:-1], grids[1:], strict=True):
                if k == "straight control":
                    continue
                j, s = ridge.cap_candidates(d["uv"][a:b], d["x"][a:b], w)
                if s > 0.012:
                    score += d["y"][a + j] - 0.4
            opt.append((score, w.tolist()))
    w = max(opt)[1]
    with np.load(WORK / "bend-features-calibration.npz") as f:
        d = dict(f)
        test = []
        off = 0
        for k, n in zip(d["kind"], d["size"], strict=True):
            j, s = ridge.cap_candidates(d["uv"][off : off + n], d["x"][off : off + n], w)
            test.append((str(k), s, float(d["y"][off + j])))
            off += n
        threshold = max(
            0.010, float(np.quantile([s for k, s, _ in test if k == "straight control"], 0.96))
        )
    path = WORK / "bend-head.json"
    params = json.loads(path.read_bytes())
    stats = {
        k: dict(
            n=len(rs),
            accepted=sum(s >= threshold for _, s, _ in rs),
            located=sum(s >= threshold and y >= 0.40 for _, s, y in rs),
        )
        for k in sorted({k for k, _, _ in test})
        if (rs := [v for v in test if v[0] == k])
    }
    params.update(capWeights=w, capThreshold=threshold, capValidation=stats)
    path.write_text(json.dumps(params, indent=2))
    print("ridge cap", w, threshold, stats, flush=True)


if __name__ == "__main__":
    prepare()
    fit()
    fit_cap()
