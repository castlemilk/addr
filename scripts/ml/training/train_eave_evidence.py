"""Learn eave likelihoods on the existing training split, with no access to test marks."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
from shapely import from_wkt
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_eave_evidence as model
from .. import roof_wall_sections as wall
from .collect_wall_sections import locate
from .reserve_cover_spans import jobs
from .reserve_eave_evidence import CACHE, OUT, audit, check_grid, digest, parent, read, save
from .train_lower_returns import numeric

G = 0.125
SEED = 20261215


def collect(j):
    cv2.setNumThreads(1)
    group, tile, _, _, spec = j
    if group not in ("fit", "validation"):
        raise ValueError("Development only")
    rows, origins, folder = locate(j)
    with rasterio.open(spec["path"]) as src:
        check_grid(src, tile, 0.5)
    heights = audit.frozen.data.raster(spec)
    used = set()
    entries = []
    feats = []
    rgb_count = None
    for a in rows:
        uid = a["uid"]
        if uid in used or uid not in origins:
            continue
        used.add(uid)
        p = from_wkt(a["p"])
        if len(p.exterior.coords) != 5:
            continue
        rgb = cv2.imread(str(folder / (uid + ".png")))[:, :, ::-1].copy()
        if hashlib.sha256(rgb.tobytes()).hexdigest() != a["sha"]:
            raise ValueError("Different photo")
        box = model.frame(p, G, rgb.shape)
        if box is None:
            continue
        z = wall.grid(rgb, G, heights, np.asarray(origins[uid]) * G, 0.5)
        if z is None:
            continue
        raw = model.optical.scan(rgb, G, *box, np.zeros(2))
        here = model.optical.inspect(raw, *box[1:])
        if group == "fit" and (here["sides"] < 3 or here["support"] < 0.35):
            continue
        entries.append(dict(uid=uid, tile=tile, sha=a["sha"], supported=here["sides"]))
        if rgb_count is None:
            rgb_count = model.strips(box, rgb, G).shape[-1]
        feats.append(model.strips(box, rgb, G, z))
        if len(entries) >= (62 if group == "fit" else 32):
            break
    return entries, np.asarray(feats, dtype="f4"), rgb_count


def bank(group):
    js = list(jobs(group))
    entries = []
    blocks = []
    widths = set()
    with ProcessPoolExecutor(3) as pool:
        for items, features, w in pool.map(collect, js):
            if items:
                entries.extend(items)
                blocks.append(features)
                widths.add(w)
    if len(widths) != 1:
        raise ValueError("Feature width changed")
    return entries, np.concatenate(blocks), widths.pop()


def disjoint(groups):
    for key in ("uid", "sha", "tile"):
        seen = set()
        for rows in groups:
            values = {r[key] for r in rows}
            if values & seen:
                raise ValueError("Shared " + key)
            if key != "tile" and len(values) != len(rows):
                raise ValueError("Repeat " + key)
            seen.update(values)


def train():
    if (OUT / "locked.json").exists() or (OUT / "fit.json").exists():
        raise ValueError("Already fitted")
    parent()
    fit, x, rgb_count = bank("fit")
    cal, v, n = bank("validation")
    if n != rgb_count:
        raise ValueError("Feature count mismatch")
    fresh = read(OUT / "allocation.json")["items"]
    prior = list({r["uid"]: r for r in read(audit.OUT / "checks.json")}.values())
    disjoint([fit, cal, prior, fresh])
    print("train", x.shape, "validation", v.shape, flush=True)
    # Soft targets tolerate a little gutter width and 10-12.5 cm quantisation.
    axis = model.OFFSETS
    idx = np.where((np.abs(axis) <= 0.3 + 1e-4) | (np.arange(len(axis)) % 3 == 2))[0]
    y = np.broadcast_to(np.exp(-0.5 * (axis[idx] / 0.225) ** 2), x[:, :, idx, 0].shape).flatten()
    results = {}
    for mode, width in [("colour", rgb_count), ("combined", x.shape[-1])]:
        features = x[:, :, idx, :width].reshape(-1, width)
        estimator = ExtraTreesRegressor(
            n_estimators=40,
            max_depth=12,
            min_samples_leaf=14,
            max_features=0.45,
            random_state=SEED,
            n_jobs=3,
        )
        estimator.fit(features, y)
        weights = numeric(estimator)
        file = OUT / (mode + ".npz")
        np.savez_compressed(file, **weights)
        matrix = v[:, :, :, :width].reshape(-1, width)
        actual = model.tree_predict(matrix, dict(np.load(file, allow_pickle=False)))
        np.testing.assert_allclose(actual, estimator.predict(matrix), atol=1e-7)
        sc = actual.reshape(-1, len(axis))
        err = np.abs(axis[sc.argmax(1)])
        results[mode] = dict(
            weight=digest(file),
            width=width,
            calibrationEdges=len(err),
            within35cm=int((err <= 0.35).sum()),
            meanError=float(err.mean()),
        )
        print(mode, results[mode], flush=True)
        np.save(CACHE / (mode + ".npy"), sc.reshape(-1, 4, len(axis)))
    save(
        OUT / "fit.json",
        dict(
            fit=fit,
            validation=cal,
            seed=SEED,
            results=results,
            trainer=digest(Path(__file__)),
            allocation=digest(OUT / "allocation.json"),
            measurements=hashlib.sha256(model_source().encode()).hexdigest(),
        ),
    )


def model_source():
    import inspect

    return "".join(
        inspect.getsource(f) for f in (model.frame, model.strips, model.scores)
    ) + repr(model.OFFSETS)


if __name__ == "__main__":
    train()
