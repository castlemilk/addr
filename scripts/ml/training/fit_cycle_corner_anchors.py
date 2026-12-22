"""Train the coupled corner term and calibrate it on geographically separate examples."""

from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import cycle_corner_anchors as cycle
from . import run_corner_anchors as run
from .judge_whole_eaves import measure
from .run_corner_anchors import OUT, WORK, digest, fit, model, save

MODEL = WORK / "corner.joblib"
LOCK = OUT / "cycle-fit.json"


def train():
    rows = []
    labels = []
    n = 0
    for _, p, g, rgb, raw in fit.cases("train"):
        mesh = cycle.intersections(p, g)
        if mesh is None:
            continue
        e = model.evidence(rgb, p, raw)
        x = cycle.rays(e, mesh, g)
        n += 1
        valid = np.minimum(mesh[3], np.roll(mesh[3], 1)) * g > 0.45
        y = (
            np.linalg.norm(
                mesh[0] - mesh[0][:, cycle.ZERO, cycle.ZERO][:, None, None, :], axis=-1
            )
            * g
        )
        y = y.reshape(x.shape[:2])
        keep = valid[:, None] & ((y <= 0.245) | (y >= 0.36))
        rows.append(x[keep])
        labels.append(y[keep] < 0.245)
    X = np.vstack(rows)
    z = np.concatenate(labels)
    clf = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=12,
        learning_rate=0.07,
        l2_regularization=3,
        min_samples_leaf=48,
        random_state=fit.SEED,
        early_stopping=False,
    )
    clf.fit(X, z, sample_weight=np.where(z, 10.0, 1.0))
    with MODEL.open("xb") as f:
        joblib.dump(clf, f, compress=3)
    return clf, dict(roofs=n, examples=len(z), positive=int(z.sum()), dimensions=X.shape[1])


def challenge(p, g, seed):
    yield from fit.faults(p, g, seed)
    mesh = cycle.intersections(p, g)
    if mesh is None:
        return
    pts, t, n, length = mesh
    rng = np.random.default_rng(seed + 500)
    for k in range(5):
        for _ in range(100):
            idx = rng.choice(len(t), min(3, len(t)), replace=False)
            state = np.full(len(t), cycle.ZERO)
            state[idx] += rng.choice([-4, -3, -2, 2, 3, 4], len(idx))
            v = pts[np.arange(len(t)), np.roll(state, 1), state]
            q = cycle.Polygon(v)
            if (
                q.is_valid
                and (np.sum((np.roll(v, -1, 0) - v) * t, axis=1) * g > 0.3).all()
                and (q ^ p).area < 0.14 * p.area
            ):
                yield "joint" + str(k), q
                break


def examples(role, models):
    for j, (key, p, g, rgb, raw) in enumerate(fit.cases(role)):
        for kind, base in challenge(p, g, fit.SEED + j + 100 * int(role == "check")):
            data = model.evidence(rgb, base, raw)
            draft, strength, log = cycle.fit_polygon(data, base, g, *models)
            yield key, kind, base, draft, g, p, strength, log


def main():
    cv2.setNumThreads(1)
    fit.verify()
    corner, desc = train()
    print(desc)
    models = (corner, run.parameters()[0][1])
    validation = []
    for k, s, p, q, g, y, v, _ in examples("calibration", models):
        validation.append(
            dict(
                code=k,
                kind=s,
                value=v,
                **measure(p, q, y, g),
                base=measure(p, p, y, g),
                lost=run.calib.loss(p, q, y, g)["lost"],
            )
        )
    grid = [fit.summarize(validation, threshold) for threshold in np.arange(0.05, 1.90, 0.05)]
    allowed = [x for x in grid if x["falseAdd"] == x["falseCut"] == x["lost"] == x["intact"] == 0]
    best = min(allowed, key=lambda x: (x["missed"], -x["iou"], -x["cut"]))
    print(best)
    save(
        LOCK,
        dict(
            training=desc,
            grid=grid,
            selected=best,
            files={
                str(k): digest(k)
                for k in (
                    MODEL,
                    Path(__file__),
                    Path(cycle.__file__),
                    run.LOCK,
                    Path(cycle.support.__module__.replace(".", "/") + ".py"),
                )
            },
        ),
    )


if __name__ == "__main__":
    main()
