"""Learn wing continuation from non-local roofs, then test on separate survey tiles."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union

from ..roof_missing_wings import proposals, unit
from ..roof_wing_continuity import continuity
from .train_level_support import (
    OUT as LEVELS,
)
from .train_level_support import (
    WORK as CACHE,
)
from .train_level_support import (
    development,
    digest,
    image,
    infer,
    isolated,
    read,
    replication,
    roof_data,
    write,
)

OUT = LEVELS / "wings"
WORK = CACHE / "wings"


def roster(group):
    if group == "train":
        data = development("train")
        rows = [*roof_data("pixels", data), *roof_data("selection", data)]
    elif group in ("confirmation", "unseen"):
        rows = list(enumerate(isolated(group)))
    else:
        rows = list(
            roof_data(group, replication() if group == "repeat" else development("validation"))
        )
    if [s["input"]["id"] for _, s in rows] != read(LEVELS / (group + "-ids.json")):
        raise ValueError("Changed split")
    return rows


def survey(s):
    r, q = s["input"], s["reference"]
    g = r["metresPerPixel"]
    top = shape(q["levels"][0]["outline"])
    if not top.is_valid or top.interiors or top.area * g * g < 30:
        return None
    roof = top.simplify(0.12 / g)
    other = [shape(z["outline"]).buffer(0) for z in q["levels"][1:]]
    low = unary_union(other).difference(top) if other else None
    seed = int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16)
    return roof, low, np.asarray(image(r)), g, seed


def examples(job):
    idx, s = job
    cv2.setNumThreads(1)
    info = survey(s)
    if info is None:
        return
    roof, low, rgb, g, seed = info
    rng = np.random.default_rng(seed + 397)
    pts = np.array(roof.exterior.coords[:-1])
    if not roof.exterior.is_ccw:
        pts = pts[::-1]
    z, meta = [], []

    def add(points, typ):
        patch = Polygon(points)
        if not patch.is_valid or patch.area * g * g < 0.65:
            return
        if np.min(points) < 1 or (points >= np.array(rgb.shape[:2][::-1]) - 1).any():
            return
        proportion = patch.intersection(roof).area / patch.area
        other = patch.intersection(low).area / patch.area if low is not None else 0
        if 0.2 < proportion < 0.8 and other < 0.15:
            return
        z.append(points)
        meta.append([idx, typ, proportion, other])

    # Counterfactuals on the very same eaves. Continue inside a surveyed
    # polygon or past it. Include realistic shifts in the input boundary.
    for j in rng.permutation(len(pts))[:10]:
        a, b = pts[j], pts[(j + 1) % len(pts)]
        w = np.linalg.norm(b - a) * g
        if w < 1.8:
            continue
        u = unit(b - a)
        normal = u[::-1] * [1, -1]
        for step in range(2):
            depth = rng.uniform(0.68, 4.7)
            span = w if step == 0 else rng.uniform(1.5, min(w, 7))
            x = a if rng.random() < 0.5 else b - span * u / g
            y = x + span * u / g
            for internal in [True, False]:
                d = depth * normal / g
                edge = np.array([x, x, y, y]) + np.array([-d, [0, 0], [0, 0], -d])
                if not internal:
                    edge += d
                edge += rng.uniform(-0.33, 0.33, size=(1, 2)) / g
                add(edge, step)
        # Short bites entirely inside a plane train continuation in the
        # middle of an overlong roof, where the true stop may be far away.
        d = rng.uniform(0.8, 2.9) * normal / g
        add(np.array([a - 2 * d, a - d, b - d, b - 2 * d]), 2)
    # Real distractors near gutter shadows and adjoining levels.
    for opt in proposals(rgb, roof, g):
        if opt.kind == "wing":
            add(opt.points, 3)
    if not z:
        return
    return continuity(rgb, g, z), meta


def extract():
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    xx = []
    tt = []
    with ProcessPoolExecutor(5) as pool:
        for i, res in enumerate(pool.map(examples, roster("train"), chunksize=12)):
            if res is not None:
                xx.append(res[0])
                tt.extend(res[1])
            if i % 1500 == 1499:
                print(i + 1, flush=True)
    x, t = np.vstack(xx), np.array(tt)
    if not np.isfinite(x).all():
        raise ValueError("Corrupt examples")
    np.savez(WORK / "train.npz", x=x, t=t, roster=digest(LEVELS / "train-ids.json"))
    print(x.shape, len(np.unique(t[:, 0])), flush=True)


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .train_interior_valleys import export

    with np.load(WORK / "train.npz") as data:
        x, t = data["x"], data["t"]
        if str(data["roster"]) != digest(LEVELS / "train-ids.json"):
            raise ValueError("Unexpected split")
    other = t[:, 3] >= 0.15
    positive = (t[:, 2] >= 0.8) & ~other
    info = dict(
        roofs=len(np.unique(t[:, 0])),
        trainingIds=digest(LEVELS / "train-ids.json"),
        examples=len(t),
        positive=int(positive.sum()),
        differentLevel=int(other.sum()),
        heads={},
    )
    for name, target, cost in [
        ("continue", positive, np.where(other, 3.0, 1.0)),
        ("crossing", other, np.where(other, 4.0, 1.0)),
    ]:
        clf = HistGradientBoostingClassifier(
            max_iter=108,
            max_leaf_nodes=15,
            min_samples_leaf=48,
            learning_rate=0.105,
            early_stopping=False,
            random_state=725,
            l2_regularization=3.0,
        )
        clf.fit(x, target, sample_weight=cost)
        weights = export(clf)
        np.testing.assert_allclose(
            infer(x[::311], weights), clf.predict_proba(x[::311])[:, 1], atol=1.0e-6
        )
        np.savez_compressed(OUT / (name + ".npz"), **weights)
        info["heads"][name] = digest(OUT / (name + ".npz"))
        print(name, flush=True)
    write(OUT / "fit.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["extract", "fit", "train"])
    mode = parser.parse_args().stage
    if mode in ("extract", "train"):
        extract()
    if mode in ("fit", "train"):
        fit()
