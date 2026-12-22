"""Train a directed eave scorer on separate aerials with surveyed roof levels."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely import contains_xy

from ..roof_level_support import mag, segments
from ..roof_missing_wings import unit
from ..roof_wing_edges import features
from .train_canopy import OUT as EARLIER
from .train_canopy import WORK as CACHE
from .train_canopy import digest, load_data, read, roster, split_check, survey, write

OUT = EARLIER / "wings"
WORK = CACHE / "wings"


def examples(row):
    cv2.setNumThreads(1)
    data = survey(row)
    if not data or row["reference"]["policy"] not in ("intact", "separate"):
        return
    p, _, rgb, g, seed = data
    rng = np.random.default_rng(seed + 1887)
    pts = np.asarray(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        pts = pts[::-1]
    delta = np.roll(pts, -1, axis=0) - pts
    length = mag(delta) * g
    u = unit(delta)
    n = u[:, ::-1] * [-1, 1]
    lines = segments(rgb, g)
    if not len(lines):
        return
    mids = lines.mean(1)
    # Label actual detected runs by comparing to a survey eave with the
    # same bearing and sufficient overlap. Ignore the ambiguous band.
    d = unit(lines[:, 1] - lines[:, 0])
    offset = (mids[:, None] - pts) * g
    span = (offset * u).sum(-1)
    across = np.abs((offset * n).sum(-1))
    along = mag(lines[:, 1] - lines[:, 0]) * g
    cost = across + np.maximum(0, np.maximum(-span, span - length) + 0.28 * along[:, None])
    cost[np.abs(d @ u.T) < 0.988] = np.inf
    nearest = cost.argmin(1)
    distance = cost.min(1)
    pos = np.flatnonzero(distance < 0.35)
    # Hard negatives include parallel tiles, internal seams and dark edges
    # created by adjoining lower covers.
    close = (np.maximum(0, np.maximum(-span, span - length)) ** 2 + across**2).min(1) < 3.5**2
    neg = np.flatnonzero((distance > 0.90) & close)
    raw = []
    directions = []
    labels = []

    def add(e, normal, y):
        if np.min(e) < 1 or (e >= np.array(rgb.shape[:2][::-1]) - 1).any():
            return
        raw.append(e)
        directions.append(normal)
        labels.append(y)

    for i in rng.permutation(pos)[:6]:
        normal = d[i, ::-1] * [-1, 1]
        normal = normal * np.sign(normal @ n[nearest[i]])
        add(lines[i], normal, True)
        if rng.random() < 0.45:
            add(lines[i], -normal, False)
    for i in rng.permutation(neg)[:8]:
        a = d[i, ::-1] * [-1, 1]
        toward = (pts.mean(0) - mids[i]) @ a
        add(lines[i], a * (1 if toward >= 0 else -1), False)
    # Paired true and displaced strips at varied lengths and positions.
    # The sign of the displacement is independent of the roof bearing.
    for i in rng.permutation(np.flatnonzero(length > 1.6))[:4]:
        width = rng.uniform(1.2, min(8.0, length[i]))
        start = rng.uniform(0, length[i] - width)
        e = pts[i] + np.array([start, start + width])[:, None] * u[i] / g
        add(e + n[i] * rng.uniform(-0.22, 0.22) / g, n[i], True)
        shift = e + n[i] * rng.choice([-1, 1]) * rng.uniform(0.85, 3.1) / g
        inside = shift.mean(0) + np.array([-0.5, 0.5])[:, None] * n[i] / g
        if contains_xy(p, *inside.T).all() or not contains_xy(p, *inside.T).any():
            add(shift, n[i], False)
    if not raw or not any(labels):
        return
    return (
        row["input"]["id"],
        features(rgb, g, np.array(raw), np.array(directions)),
        np.array(labels),
    )


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    split = split_check()
    with ProcessPoolExecutor(5) as pool:
        for group in ("train", "calibration"):
            rows = [v for v in pool.map(examples, (s for _, s in roster(group)), chunksize=16) if v]
            x = np.vstack([v[1] for v in rows])
            y = np.concatenate([v[2] for v in rows])
            path = WORK / (group + ".npz")
            np.savez(path, x=x, y=y)
            meta = dict(
                sha=digest(path),
                split=split[group],
                ids=[v[0] for v in rows],
                roofs=len(rows),
                runs=len(y),
                positive=int(y.sum()),
            )
            write(WORK / (group + ".json"), meta)
            print(group, len(rows), x.shape, y.sum())


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    from ..roof_interior_valleys import logits
    from .train_interior_valleys import export

    x, y, train = load_data("train", WORK)
    v, t, cal = load_data("calibration", WORK)
    if set(train["ids"]) & set(cal["ids"]):
        raise ValueError("Shared calibration roof")
    net = HistGradientBoostingClassifier(
        max_iter=145,
        max_leaf_nodes=21,
        max_depth=6,
        min_samples_leaf=28,
        learning_rate=0.09,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=820,
    )
    net.fit(x, y)
    head = export(net)
    score = logits(v, head)
    np.testing.assert_allclose(score, net.decision_function(v), atol=1e-5)
    s = 1 / (1 + np.exp(-score))
    # Mark reliable runs at the 95th percentile of the negative calibration
    # pool. Weaker segments can corroborate a run but cannot initiate a move.
    limit = float(np.quantile(s[~t], 0.95))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "eaves.npz"
    np.savez_compressed(path, **head)

    def brief(info):
        return {k: v for k, v in info.items() if k != "ids"}

    model = dict(
        train=brief(train),
        calibration=brief(cal),
        sha=digest(path),
        earlier=digest(EARLIER / "model.json"),
        limit=limit,
        validation=dict(
            auc=float(roc_auc_score(t, s)),
            true=int((t & (s >= limit)).sum()),
            false=int((~t & (s >= limit)).sum()),
            missed=int((t & (s < limit)).sum()),
        ),
    )
    write(OUT / "model.json", model)
    print(model)


def weights():
    config = read(OUT / "model.json")
    path = OUT / "eaves.npz"
    if config["sha"] != digest(path) or config["earlier"] != digest(EARLIER / "model.json"):
        raise ValueError("Stale wing model")
    with np.load(path) as bundle:
        return dict(bundle), config["limit"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "fit"])
    globals()[parser.parse_args().action]()
