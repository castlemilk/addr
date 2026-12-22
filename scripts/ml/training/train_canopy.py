"""Fit extra canopy evidence on separate roofs. Originals stay unaltered."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.geometry import Polygon

from ..roof_canopy import describe_canopy, greenery
from ..roof_corner_completion import feasible
from ..roof_level_support import mag, sample, segments
from ..roof_missing_wings import proposals, unit
from .train_corner_completion import (
    OUT as EARLIER,
)
from .train_corner_completion import (
    WORK as CACHE,
)
from .train_corner_completion import (
    digest,
    load_data,
    read,
    roster,
    split_check,
    survey,
    write,
)

OUT = EARLIER / "canopy"
WORK = CACHE / "canopy"


def examples(row):
    cv2.setNumThreads(1)
    data = survey(row)
    if not data or row["reference"]["policy"] not in ("intact", "separate"):
        return
    p, _, rgb, g, seed = data
    rng = np.random.default_rng(seed + 509)
    # Natural turns on an intact main roof remain negatives, even with a
    # different surface visible below. Include unaltered and shifted copies.
    rows = [
        (o.ring, o.points, False)
        for o in proposals(rgb, p, g, corners_only=True)
        if len(o.points) == 4 and feasible(o.points, rgb, g)
    ]
    pts = np.asarray(p.exterior.coords[:-1])
    t = np.linspace(-1.4, 1.4, 13) / g
    offsets = np.stack(np.meshgrid(t, t), axis=-1)
    leaf = greenery(sample(rgb, pts[:, None, None] + offsets)).mean((1, 2))
    # Sample across small and large obstructions. Do not use a square
    # template or align the cut to the nominal 2 m used in the backtest.
    for i in np.flatnonzero(leaf > 0.08):
        v = pts[i]
        sides = pts[[(i - 1) % len(pts), (i + 1) % len(pts)]] - v
        cap = np.minimum(7.0, mag(sides) * g - 1.4)
        if cap.min() < 1.05 or abs(unit(sides)[0] @ unit(sides)[1]) > 0.16:
            continue
        for _ in range(3):
            arms = np.exp(rng.uniform(np.log(0.75), np.log(cap)))
            a, b = v + unit(sides) * arms[:, None] / g
            q = np.stack([a, v, b, a + b - v])
            if feasible(q, rgb, g) and Polygon(q).difference(p).area < 1e-6:
                rows.append((np.roll(pts, -i, axis=0), q, True))
    n = len(rows)
    for r, q, y in rows[:n]:
        delta = rng.uniform(-0.36, 0.36, (1, 2)) / g
        if feasible(q + delta, rgb, g):
            rows.append((r + delta, q + delta, y))
    if not rows:
        return
    rings, quads, y = zip(*rows, strict=True)
    x = describe_canopy(rgb, g, segments(rgb, g), quads, rings)
    return row["input"]["id"], x, np.array(y, dtype=bool)


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    groups = split_check()
    with ProcessPoolExecutor(5) as pool:
        for name in ("train", "calibration"):
            rows = [r for r in pool.map(examples, (s for _, s in roster(name)), chunksize=14) if r]
            x = np.concatenate([r[1] for r in rows])
            y = np.concatenate([r[2] for r in rows])
            path = WORK / (name + ".npz")
            np.savez(
                path, x=x, y=y, sources=np.repeat(np.arange(len(rows)), [len(r[1]) for r in rows])
            )
            meta = dict(
                sha=digest(path),
                split=groups[name],
                ids=[r[0] for r in rows],
                roofs=len(rows),
                negatives=int((~y).sum()),
                positives=int(y.sum()),
                dense=int((x[:, 0] >= 0.6).sum()),
            )
            write(WORK / (name + ".json"), meta)
            print(name, x.shape, {k: v for k, v in meta.items() if k != "ids"})


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from ..roof_canopy import eligible, predict
    from ..roof_interior_valleys import logits
    from .train_interior_valleys import export

    OUT.mkdir(parents=True, exist_ok=True)
    x, y, train = load_data("train", WORK)
    v, t, cal = load_data("calibration", WORK)
    if set(train["ids"]) & set(cal["ids"]):
        raise ValueError("Shared fit and calibration roof")
    use = (x[:, 0] >= 0.10) & (x[:, 1] >= 0.08)
    with np.load(WORK / "train.npz") as archive:
        fit_roofs = len(np.unique(archive["sources"][use]))
    x, y = x[use], y[use]
    weight = np.where(y, 1.0, 24.0) * np.where(x[:, 0] > 0.5, 2.0, 1.0)
    tree = HistGradientBoostingClassifier(
        max_iter=170,
        max_leaf_nodes=13,
        max_depth=5,
        l2_regularization=3.0,
        min_samples_leaf=18,
        learning_rate=0.07,
        random_state=215,
        early_stopping=False,
    )
    tree.fit(x, y, sample_weight=weight)
    model = export(tree)
    s = logits(v, model)
    np.testing.assert_allclose(s, tree.decision_function(v), atol=1.0e-5)
    ok = eligible(v)
    mirrored = eligible(v, opposite=True)
    negatives = ok & ~t
    if negatives.sum() < 25 or (mirrored & ~t).sum() < 25:
        raise ValueError("Insufficient genuine returns")
    near = max(1.5, float(s[negatives].max()) + 0.25)
    limit = dict(near=near, far=max(near, float(s[mirrored & ~t].max()) + 0.25))
    chosen, _ = predict(v, (model, limit))
    ok = ok | mirrored

    def brief(m):
        return {k: v for k, v in m.items() if k != "ids"}

    stats = dict(
        train=brief(train),
        calibration=brief(cal),
        limit=limit,
        used=dict(
            roofs=fit_roofs,
            total=int(len(y)),
            positives=int(y.sum()),
            negatives=int((~y).sum()),
            dense=int((x[:, 0] >= 0.6).sum()),
        ),
        earlier=digest(EARLIER / "model.json"),
        check={},
    )
    stats["check"] = dict(
        active=int(sum(ok & t)),
        negatives=int(sum(ok & ~t)),
        hits=int(sum(chosen & ok & t)),
        errors=int(sum(chosen & ok & ~t)),
    )
    fn = OUT / "canopy.npz"
    np.savez_compressed(fn, **model)
    stats["sha"] = digest(fn)
    write(OUT / "model.json", stats)
    print(stats["used"], limit, stats["check"])


def weights():
    cfg = read(OUT / "model.json")
    path = OUT / "canopy.npz"
    if cfg["sha"] != digest(path) or cfg["earlier"] != digest(EARLIER / "model.json"):
        raise ValueError("Changed model")
    with np.load(path) as a:
        return dict(a), cfg["limit"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "fit"])
    {"prepare": prepare, "fit": fit}[parser.parse_args().action]()
