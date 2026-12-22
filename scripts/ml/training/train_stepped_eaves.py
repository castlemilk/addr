"""Train only from independent Swiss surveys. Never import local answers into fitting."""

import hashlib
import inspect
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import shapely
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_stepped_eaves as model
from ..roof_interior_valleys import logits
from . import train_wing_continuity as bank
from .reserve_eave_routing import digest, read, save
from .train_interior_valleys import export
from .train_missing_wings import losses

OUT = Path("docs/roof-model-loops/stepped-eaves")
WORK = Path(".run/roof-model-loop/stepped-eaves")
PRIOR = OUT.parent / "eave-routing"
SEED = 27191
SETS = ("train", "calibration", "confirmation", "unseen")


def manifest(rows):
    return [
        [r["input"]["id"], r["input"]["tile"], r["input"]["image"]["sha256"]] for _, r in rows
    ]


def reserve():
    if (
        digest(PRIOR / "report.json")
        != "ce03875707f0c37ae91eb7420e297a72cc63877b987e8143623ceefeb8011da2"
    ):
        raise ValueError("Stale comparator")
    groups = {k: manifest(bank.roster(k)) for k in SETS}
    groups["local"] = [
        [a["code"], None, a["frame"]] for a in read(PRIOR / "predictions.json")["local"]
    ]
    for j in range(3):
        used = set()
        for name, items in groups.items():
            values = {a[j] for a in items if a[j]}
            if values & used:
                raise ValueError(
                    ("Shared building, sheet or capture", name, j, len(values & used))
                )
            used.update(values)
    save(OUT / "splits.json", groups)
    print(
        "Disjoint",
        [(key, len(items), len({r[1] for r in items if r[1]})) for key, items in groups.items()],
    )


def example(row):
    cv2.setNumThreads(1)
    roof, low, rgb, g, seed = bank.survey(row)
    rng = np.random.default_rng(seed + SEED)
    xy = np.array(roof.exterior.coords[:-1])
    if not roof.exterior.is_ccw:
        xy = xy[::-1]
    jobs = []
    kind = []

    def add(a, u, v, x1, x2, d, h, t):
        # d is the signed distance to the true outer edge.
        rect = model.rectangles(
            a + (d - h) * v / g, u, v, np.array(x1 / g), np.array(x2 / g), np.array(h / g)
        )
        if np.any(rect < 1.3 / g) or np.any(rect >= np.array(rgb.shape[1::-1]) - 1.3 / g):
            return
        jobs.append(rect)
        kind.append(t)

    wing = any(k == "wing" for k, _ in losses(roof, g, seed))
    for i in rng.permutation(len(xy))[:12]:
        a, b, c = xy[i], xy[(i + 1) % len(xy)], xy[(i + 2) % len(xy)]
        width = np.linalg.norm(b - a) * g
        if width < 1.6:
            continue
        u = model.unit(b - a)
        v = u[::-1] * [1, -1]
        dx, dy = float((xy[i - 1] - a) @ (-v) * g), float((c - b) @ (-v) * g)
        ledge = min(dx, dy)
        step = (
            ledge >= 0.65
            and len(xy) > 4
            and (
                u @ model.unit(xy[i - 1] - xy[i - 2]) > 0.98
                or u @ model.unit(xy[(i + 3) % len(xy)] - c) > 0.98
            )
        )
        if step:
            for jitter in [0, 0.22]:
                # The apparent base is at a real shoulder. Include partially hidden ends.
                add(
                    a,
                    u,
                    v,
                    rng.uniform(-jitter, jitter),
                    width + rng.uniform(-jitter, jitter),
                    rng.uniform(-jitter, jitter),
                    min(ledge, 12),
                    1,
                )
            add(a, u, v, 0, width, rng.uniform(0.6, 1.8), min(ledge, 10) + 1, 2)
        if not step and rng.random() > 0.8:
            continue
        h = (
            rng.uniform(0.85, min(16, max(2.5, ledge)))
            if rng.random() < 0.3
            else rng.uniform(0.8, 5.5)
        )
        span = rng.uniform(1.5, min(width, 10)) if rng.random() < 0.7 else width
        start = rng.uniform(0, max(0, width - span))
        # Crops inside, short of, and across a true boundary. A distractor
        # beyond it may be a paved gap or a separate level of the same building.
        add(a, u, v, start, start + span, rng.uniform(-0.18, 0.18), h, 3)
        add(a, u, v, start, start + span, -rng.uniform(0.6, 3), h, 4)
        add(a, u, v, start, start + span, h + rng.uniform(-0.35, 0.35), h, 5)
        add(a, u, v, 0, width, rng.uniform(0.5, 1.1) * h, h, 6)
    if not jobs:
        return None
    rects = np.array(jobs)
    polys = shapely.polygons(rects)
    area = shapely.area(polys)
    share = shapely.area(shapely.intersection(roof, polys)) / area
    level = (
        shapely.area(shapely.intersection(low, polys)) / area
        if low is not None
        else np.zeros(len(polys))
    )
    distance = shapely.distance(shapely.points(rects[:, 1:3]), roof.boundary).max(1) * g
    # The far edge must actually run along the surveyed eave, not across a courtyard.
    mid = shapely.distance(shapely.points(rects[:, 1:3].mean(1)), roof.boundary) * g
    good = (share > 0.9) & (level < 0.06)
    ends = (distance < 0.36) & (mid < 0.32) & good
    meta = np.column_stack([share, level, good, ends, kind])
    return model.describe(rgb, g, rects), meta, wing


def feature_digest():
    funcs = (model.describe, model.rectangles)
    return hashlib.sha256("".join(map(inspect.getsource, funcs)).encode()).hexdigest()


def extract():
    rows = bank.roster("train")
    if manifest(rows) != read(OUT / "splits.json")["train"]:
        raise ValueError("Wrong sites")
    blocks = []
    labels = []
    ids = []
    wings = 0
    with ProcessPoolExecutor(5) as pool:
        for i, result in enumerate(pool.map(example, (r for _, r in rows), chunksize=24)):
            if result is not None:
                x, t, wing = result
                blocks.append(x)
                labels.append(t)
                ids.extend([i] * len(x))
                wings += int(wing)
            if i % 1000 == 999:
                print(i + 1, flush=True)
    x, t = np.vstack(blocks), np.vstack(labels)
    np.savez(
        WORK / "examples.npz",
        x=x,
        t=t,
        ids=ids,
        steps=wings,
        inputs=digest(OUT / "splits.json"),
        features=feature_digest(),
    )
    print(x.shape, wings, Counter(t[:, -1]))


def fit():
    with np.load(WORK / "examples.npz") as d:
        if (
            str(d["inputs"]) != digest(OUT / "splits.json")
            or str(d["features"]) != feature_digest()
        ):
            raise ValueError("Stale samples")
        x, t, ids = d["x"], d["t"], d["ids"]
        meta = dict(
            roofs=len(np.unique(ids)),
            wings=int(d["steps"]),
            features=feature_digest(),
            rows=len(t),
            levelNegatives=int((t[:, 1] > 0.1).sum()),
            survey=digest(OUT / "splits.json"),
            trainer=digest(Path(__file__)),
            weights={},
        )
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite")
    for name, j in [("inside", 2), ("stop", 3)]:
        y = t[:, j].astype(int)
        weights = np.where((t[:, 4] == 1) | (t[:, 1] > 0.1), 2.5, 1.0)
        clf = HistGradientBoostingClassifier(
            learning_rate=0.09,
            max_iter=105,
            max_leaf_nodes=21,
            min_samples_leaf=36,
            early_stopping=False,
            l2_regularization=1.7,
            random_state=SEED,
        )
        clf.fit(x, y, sample_weight=weights)
        f = OUT / (name + ".npz")
        table = export(clf)
        if not f.exists():
            np.savez_compressed(f, **table)
        with np.load(f) as w:
            for k, arr in table.items():
                np.testing.assert_array_equal(w[k], arr)
            np.testing.assert_allclose(
                logits(x[::47], w), clf.decision_function(x[::47]), atol=1e-8
            )
        meta["weights"][name] = dict(sha=digest(f), positive=int(y.sum()))
        print(name, meta["weights"][name])
    save(OUT / "fit.json", meta)


if __name__ == "__main__":
    reserve()
    extract()
    fit()
