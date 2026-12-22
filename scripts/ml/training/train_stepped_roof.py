"""Fit the boundary and seam heads. Only development sheets supply labels or thresholds."""

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import stepped_roof as model
from ..small_roof_elbows import probabilities
from .small_eave_returns import digest, read, write
from .stepped_roof_samples import REPORT, WORK


def table(tree, x, depth):
    nodes = [row[0].nodes for row in tree._predictors]
    fields = {
        "feature": "feature_idx",
        "threshold": "num_threshold",
        "left": "left",
        "right": "right",
        "value": "value",
    }
    data = {}
    for k, col in fields.items():
        arr = np.zeros(
            (len(nodes), max(map(len, nodes))),
            np.float64 if k in ("threshold", "value") else np.int32,
        )
        for i, node in enumerate(nodes):
            out = node[col].copy()
            if k in ("left", "right"):
                leaf = node["is_leaf"].astype(bool)
                out[leaf] = np.flatnonzero(leaf)
            arr[i, : len(node)] = out
        data[k] = arr
    data.update(bias=tree._baseline_prediction.ravel()[0], depth=np.array(depth))
    np.testing.assert_allclose(
        probabilities(x[::25], data), tree.predict_proba(x[::25])[:, 1], atol=1e-7
    )
    return data


def samples(split):
    folder = WORK / split
    keys = read(folder / "inputs.json")
    labels = read(folder / "answers.json")
    xedge, yedge, xseam, yseam = [], [], [], []
    for row in keys:
        g = row["g"]
        ref = labels[row["id"]]
        roof = Polygon(ref["ring"], ref["holes"])
        seed = Polygon(row["ring"], row["holes"])
        im = Image.open(folder / (row["id"] + ".png")).convert("RGB")
        obs = model.observation(im, seed, g)
        rng = np.random.default_rng(int(row["photo"][:12], 16))
        line = np.asarray(roof.simplify(0.12 / g).exterior.coords)
        for a, b in zip(line[:-1], line[1:], strict=True):
            delta = b - a
            length = np.linalg.norm(delta)
            if length * g < 0.46:
                continue
            n = delta[::-1] * [-1, 1] / length * (1 if roof.exterior.is_ccw else -1)
            count = max(2, round(length * g / 0.48))
            ctr = a + np.linspace(0.09, 0.91, count)[:, None] * delta
            # Registration uncertainty is symmetric; broad negatives cover parallel fascia,
            # interior roof folds, walls and differently coloured surfaces outside the roof.
            offsets = np.concatenate(
                [
                    rng.uniform(-0.13, 0.13, (count, 3)),
                    rng.uniform(0.50, 2.6, (count, 4)) * [1, -1, 1, -1],
                ],
                axis=1,
            )
            xy = (ctr[:, None] + offsets[:, :, None] * n / g).reshape(-1, 2)
            xedge.append(model.boundary_features(obs, xy, np.broadcast_to(n, (len(xy), 2))))
            yedge.append((np.abs(offsets.ravel()) < 0.2).astype(int))
        measured = ref["seams"]
        if measured:
            p = np.array([line for line, y in measured])
            y = np.array([y for line, y in measured])
            delta = p[:, 1] - p[:, 0]
            normal = delta[:, ::-1] * [-1, 1] / np.linalg.norm(delta, axis=1)[:, None]
            for jitter in [0, -0.13, 0.13] if split == "train" else [0]:
                xseam.append(model.seam_features(obs, p + normal[:, None] * jitter / g))
                yseam.append(y)
    return [[np.concatenate(x), np.concatenate(y)] for x, y in ((xedge, yedge), (xseam, yseam))]


def run():
    cv2.setNumThreads(1)
    import sklearn

    tr = samples("train")
    val = samples("validation")
    sets = [{row["id"] for row in read(WORK / s / "inputs.json")} for s in ("train", "validation")]
    assert sets[0].isdisjoint(sets[1])
    arrays = {}
    vs = {}
    report = dict(
        trainingRoofs=sorted(sets[0]),
        validationRoofs=sorted(sets[1]),
        sklearn=sklearn.__version__,
        classes={},
    )
    for name, which, target in (("boundary", 0, 1), ("step", 1, 2), ("valley", 1, 1)):
        x, y = tr[which]
        vx, vy = val[which]
        pos = y == target
        if which:
            # Treat other roof seams as a third class, with comparable total weight
            # for each type. Nearly flat roof edges are far more frequent.
            weights = np.array([len(y) / (3 * np.sum(y == k)) for k in range(3)])[y]
        else:
            weights = np.ones(len(y))
        depth = 4
        tree = HistGradientBoostingClassifier(
            max_iter=65,
            max_depth=depth,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=3.0,
            learning_rate=0.085,
            early_stopping=False,
            random_state=357,
        )
        tree.fit(x, pos, sample_weight=weights)
        data = table(tree, x, depth)
        arrays.update({name + "_" + k: v for k, v in data.items()})
        vs[name] = probabilities(vx, data)
        report["classes"][name] = dict(examples=len(y), positive=int(pos.sum()), validation=len(vy))
    np.savez_compressed(model.WEIGHTS, **arrays)
    y = val[1][1]
    # Calibrate solely on measured validation seams. Penalise suppressing real valleys
    # more heavily than declining to classify a raised junction.
    best = None
    for s in np.arange(0.42, 0.91, 0.04):
        for v in np.arange(0.14, 0.57, 0.04):
            pred = (vs["step"] >= s) & (vs["valley"] <= v)
            correct = int(((y == 2) & pred).sum())
            lost = int(((y == 1) & pred).sum())
            utility = correct - 12 * lost
            if best is None or utility > best[0]:
                best = (utility, round(float(s), 3), round(float(v), 3), correct, lost)
    report["validationStep"] = dict(
        threshold=best[1],
        maxValley=best[2],
        correct=best[3],
        raised=int((y == 2).sum()),
        wronglyCalledStep=int(
            ((y == 0) & (vs["step"] >= best[1]) & (vs["valley"] <= best[2])).sum()
        ),
        valleysSuppressed=best[4],
        trueValleys=int((y == 1).sum()),
    )
    card = dict(
        version=model.VERSION,
        weightsSha256=digest(model.WEIGHTS),
        stepThreshold=best[1],
        maxValley=best[2],
        restoreValley=0.59,
        restoreMaxStep=0.38,
    )
    write(model.WEIGHTS.with_suffix(".json"), card)
    write(REPORT / "training.json", report)
    print(
        {k: v for k, v in report.items() if k not in ("trainingRoofs", "validationRoofs")},
        flush=True,
    )


if __name__ == "__main__":
    run()
