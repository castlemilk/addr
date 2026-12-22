"""Learn surface separation and edge continuity on separate Swiss sheets."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.special import expit
from shapely import Polygon, union_all
from shapely.geometry import shape
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_eave_layers as m
from ..roof_interior_valleys import logits
from .reserve_eave_layers import HOLD, OUT, WORK, bank, data, digest, read, save
from .train_interior_valleys import export

SEED = 161222


def truth(row):
    # For constructing examples and scoring only.
    levels = [shape(k["outline"]).buffer(0) for k in row["reference"]["levels"]]
    top = levels[0]
    return top, union_all(levels)


def synthetic(x, g, rng):
    """Make a small bite, or keep the same profile at a real edge as a hard negative."""
    out = []
    for j in rng.permutation(len(x)):
        prev, a, b, end = x[(j + np.arange(-1, 3)) % len(x)]
        w = m.mag(b - a) * g
        if w < 3.3:
            continue
        u = m.unit(b - a)
        v = u[::-1] * [1, -1]
        depth = rng.uniform(0.32, 1.6)
        extent = rng.uniform(1.8, min(7, w - 0.6))
        t = rng.uniform(0.0, max(0.0, w - extent - 0.65)) if rng.random() > 0.38 else 0
        length = min(w, t + extent)
        vals = np.sort(rng.uniform(0.05, 0.95, size=rng.integers(1, 5)))
        pts = np.r_[0.0, vals, 1.0][:, None]
        sag = np.r_[0.0, rng.uniform(0.35, 1.0, size=len(vals)), 0.0][:, None]
        between = a + ((t + pts * extent) * u - sag * depth * v) / g
        arc = np.vstack([prev if t == 0 else a, between, b if length < w - 0.05 else end])
        # Same notch geometry inwards of a roof edge vs on the true edge.
        out.extend([(arc, True), (arc + v * depth / g, False)])
        break
    return out


def extract(job):
    idx, row = job
    g = row["input"]["metresPerPixel"]
    im = np.asarray(bank.image(row["input"]))
    top, full = truth(row)
    rng = np.random.default_rng(idx + SEED)
    items = []
    truth_y = []
    kinks = []
    flags = []
    if full.geom_type != "Polygon" or full.interiors or not full.is_valid:
        return []
    # Construct training starts from survey perimeters at two simplifications.
    simple = full.simplify(0.22 / g)
    x = m.ccw(simple)
    for z in m.splits(simple, g):
        a = z.patch.area
        on = z.patch.intersection(full).area / a
        low = on - z.patch.intersection(top).area / a
        items.append(z)
        truth_y.append([on, low])
    # Draw on the wrong side of a real eave to sample gardens, shadows and neighbours.
    for j in rng.permutation(len(x))[:2]:
        a, b = x[[j, (j + 1) % len(x)]]
        w = m.mag(b - a) * g
        if w < 1.3:
            continue
        u = m.unit(b - a)
        v = u[::-1] * [1, -1]
        step = rng.uniform(1.1, 5.7) / g
        length = rng.uniform(min(w, 1.6), min(10, w))
        start = a + u * rng.uniform(0, max(0.0001, w - length)) / g
        stop = start + u * length / g
        arc = np.stack([start, start + step * v, stop + step * v, stop])
        patch = Polygon(arc)
        if np.any(arc < 0.35 / g) or np.any(arc >= np.array(im.shape[1::-1]) - 0.35 / g):
            continue
        if patch.intersection(full).area < 0.06 * patch.area:
            items.append(m.Section(arc, patch, full))
            truth_y.append([0, 0])
        # The complementary strip on the inside is roofed, even with no level break.
        arc = arc - step * v
        patch = Polygon(arc)
        if patch.area < 0.45 * top.area and patch.intersection(full).area > 0.96 * patch.area:
            items.append(m.Section(arc, patch, full))
            truth_y.append([1, 1 - patch.intersection(top).area / patch.area])
    for arc, y in synthetic(x, g, rng):
        kinks.append(arc)
        flags.append(y)
    for arc, _q in m.notches(simple, g)[:8]:
        kinks.append(arc)
        flags.append(False)
    result = []
    if items:
        result.append(("section", m.describe(im, g, items), np.asarray(truth_y)))
    if kinks:
        result.append(("kink", m.notch_features(im, g, kinks), np.asarray(flags)[:, None]))
    return result


def init():
    cv2.setNumThreads(1)


def source():
    return {
        p.name: digest(p)
        for p in (
            HOLD,
            Path(__file__),
            Path(m.__file__),
            Path(m.probes.__code__.co_filename),
            Path(export.__code__.co_filename),
            Path(logits.__code__.co_filename),
        )
    }


def collect(part):
    tasks = data(part)
    dest = WORK / (part + ".npz")
    tables = defaultdict(list)
    with ProcessPoolExecutor(5, initializer=init) as pool:
        for i, res in enumerate(pool.map(extract, enumerate(tasks), chunksize=10)):
            for name, x, y in res:
                tables[name + "x"].append(x)
                tables[name + "y"].append(y)
                tables[name + "id"].append(np.full((len(y), 1), i))
            if (i + 1) % 1000 == 0:
                print(part, i + 1, flush=True)
    values = {k: np.vstack(v) for k, v in tables.items()}
    np.savez(dest, **values)
    save(OUT / (part + ".json"), dict(code=source(), sha=digest(dest), buildings=len(tasks)))


def load(part, task):
    path = WORK / (part + ".npz")
    meta = read(OUT / (part + ".json"))
    if meta["sha"] != digest(path) or meta["code"] != source():
        raise ValueError("Unbound data")
    name = "kink" if task == "straight" else "section"
    with np.load(path) as table:
        x, y, i = (table[name + j] for j in ("x", "y", "id"))
    ids = i[:, 0]
    if task == "lower":
        use = (y[:, 0] > 0.9) & ((y[:, 1] < 0.10) | (y[:, 1] > 0.85))
        return x[use], y[use, 1] > 0.85, ids[use]
    return x, y[:, 0] > 0.9, ids


def fit():
    metrics = {}
    for task in ("lower", "roof", "straight"):
        x, y, k = load("train", task)
        clf = HistGradientBoostingClassifier(
            max_iter=110,
            max_leaf_nodes=15,
            min_samples_leaf=24,
            learning_rate=0.085,
            l2_regularization=2,
            random_state=SEED,
            early_stopping=False,
        )
        clf.fit(x, y.astype(int), sample_weight=np.where(y & (task == "lower"), 2.0, 1.0))
        out = OUT / (task + ".npz")
        params = export(clf)
        if not out.exists():
            np.savez_compressed(out, **params)
        saved = dict(np.load(out))
        for n in params:
            np.testing.assert_array_equal(params[n], saved[n])
        v, t, idx = load("calibration", task)
        scores = expit(logits(v, saved))
        np.testing.assert_allclose(scores, clf.predict_proba(v)[:, 1], atol=1e-8)
        by_cut = {}
        for cut in (0.50, 0.70, 0.80, 0.9, 0.95, 0.98, 0.99, 0.995):
            choose = scores >= cut
            by_cut[str(cut)] = [int((choose & t).sum()), int((choose & ~t).sum())]
        metrics[task] = dict(
            n=len(y),
            positive=int(y.sum()),
            buildings=len(set(k)),
            positiveBuildings=len(set(k[y])),
            sha=digest(out),
            calibration=len(t),
            validationPositive=int(t.sum()),
            acceptedAndWrong=by_cut,
        )
        print(task, metrics[task], flush=True)
    save(OUT / "weights.json", dict(tasks=metrics, implementation=source(), seed=SEED))


if __name__ == "__main__":
    collect("train")
    collect("calibration")
    fit()
