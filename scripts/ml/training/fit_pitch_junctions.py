"""Learn candidate roles using the separate development sheets and optical evidence."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely import union_all
from shapely.affinity import affine_transform
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import pitch_junction_spans as spans
from .. import roof_line_field as field
from . import roof_line_field_data as parent
from .fit_roof_line_selector import targets
from .pitch_junction_data import OUT, WORK
from .small_eave_returns import digest, read, write
from .train_stepped_roof import table


def tile_features(tile):
    cv2.setNumThreads(1)
    spec = read(parent.SOURCES)[tile]
    records = read(WORK / (tile + "-spans.json"))
    old = read(parent.WORK / (tile + ".json"))
    assert [r["id"] for r in old] == [r["id"] for r in records]
    file = WORK / "endpoint.onnx"
    net = field._session(file, read(OUT / "training.json")["weights"])
    folder = Path(spec["folder"])
    mesh = dict(read(folder / (tile + ".roofs.json")))
    block = []
    labels = []
    weights = []
    used = []
    with np.load(parent.WORK / (tile + ".npz")) as raw:
        images = raw["x"]
    for row, rec, pixels in zip(old, records, images, strict=True):
        hashed = int(hashlib.sha256(row["id"].encode()).hexdigest()[:8], 16)
        if hashed % 9 == 0 or (rec["valleys"] == 0 and hashed % 5 != 0):
            continue
        tri = np.asarray(mesh[row["id"]])
        g = row["g"]
        eave = union_all([Polygon(t[:, :2]) for t in tri]).simplify(0.85, preserve_topology=True)
        centre = np.asarray(eave.bounds).reshape(2, 2).mean(0)
        roof = affine_transform(
            eave, [1 / g, 0, 0, -1 / g, 63.5 - centre[0] / g, 63.5 + centre[1] / g]
        )
        xy, x, _ = spans.chip_observation(net, pixels, roof, g)
        used.append(row["id"])
        if not len(xy):
            continue
        y = np.stack([targets(xy * g, np.asarray(ref) * g) for ref in rec["spans"]], axis=1)
        block.append(x)
        labels.append(y)
        weights.extend([1 / np.sqrt(len(y))] * len(y))
    dest = WORK / (tile + "-rank.npz")
    np.savez_compressed(dest, x=np.concatenate(block), y=np.concatenate(labels), weight=weights)
    print(tile, len(used), sum(map(len, labels)), flush=True)
    return dest, used


def fit():
    with ProcessPoolExecutor(6) as pool:
        result = list(pool.map(tile_features, sorted(read(OUT / "development.json"))))
    blocks, ys, weights = [], [], []
    ids = [i for _, rows in result for i in rows]
    assert len(set(ids)) == len(ids)
    for dest, _ in result:
        with np.load(dest) as arr:
            blocks.append(arr["x"])
            ys.append(arr["y"])
            weights.append(arr["weight"])
    x, y, w = map(np.concatenate, (blocks, ys, weights))
    trees = {}
    for i, role in enumerate(spans.ROLES):
        sample = w.copy()
        for v in (True, False):
            sample[y[:, i] == v] *= len(y) / (2 * sample[y[:, i] == v].sum())
        clf = HistGradientBoostingClassifier(
            random_state=7421,
            max_iter=140,
            max_depth=5,
            max_leaf_nodes=24,
            min_samples_leaf=24,
            learning_rate=0.065,
            l2_regularization=4,
            early_stopping=False,
        )
        clf.fit(x, y[:, i], sample_weight=sample)
        trees.update({role + "_" + k: v for k, v in table(clf, x, 5).items()})
    file = WORK / "selector.npz"
    np.savez_compressed(file, **trees)
    write(
        OUT / "selector-training.json",
        dict(
            roofs=len(ids),
            idDigest=hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(),
            proposals=len(y),
            positives=dict(zip(spans.ROLES, y.sum(0).tolist(), strict=True)),
            weights=digest(file),
            field=digest(WORK / "endpoint.onnx"),
        ),
    )
    print("Selector fitted", len(ids), len(y), y.sum(0), flush=True)


if __name__ == "__main__":
    fit()
