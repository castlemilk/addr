"""Fit the eave-specific branch and endpoint ranking on separate source roofs."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import valley_return_detector as model
from ..scene_training import atomic_json
from . import fit_missing_valleys as fit
from . import roof_face_labels as labels
from .prepare_parallel_folds import saved

roster = fit.roster
dev = fit.data.dev


def examples(job):
    a, t = job
    if a == "original":
        path, meta = dev.paths("train", t)
        rows = saved(meta)
        with np.load(path) as inp:
            chips = inp["chips"]
        for r, chip in zip(rows, chips, strict=True):
            yield (
                r["id"],
                chip,
                Polygon(r["ring"], r["holes"]),
                r["metres"],
                np.array([q["points"] for q in r["valleys"]]).reshape(-1, 2, 2),
            )
    else:
        folder, manifest, shapes = roster.files("detector")
        ids = {q["id"] for q in saved(shapes)[t]}
        for uid, im, roof, g, shift, tri in labels.crests.registered_roofs(
            folder, t, roster.old.earlier.read(manifest)["tiles"][t]
        ):
            if uid not in ids:
                continue
            chip, origin, step = model.edge.roof_chip(im, roof, g)

            def local(p, origin=origin, step=step):
                return (np.asarray(p) - origin) / step

            p = Polygon(local(roof.exterior.coords), [local(r.coords) for r in roof.interiors])
            truth = np.array(labels.swiss_lines(tri, g, shift)["valley"]).reshape(-1, 2, 2)
            yield uid, chip, p, g * step, local(truth)


def path(a, t):
    return roster.WORK / "returns" / (a + "-" + t + ".npz")


def prepare(job):
    xs = []
    ys = []
    ws = []
    ids = []
    for uid, chip, roof, g, truth in examples(job):
        ids.append(uid)
        opts, x = model.options(chip, roof, g)
        if not opts:
            continue
        pts = np.array([o["points"] for o in opts]) * g
        rates = fit.geometry.agreement(truth * g, pts)
        val = rates.max(0, initial=0)
        w = np.full(len(x), 1 / max(1, len(x) / 95) ** 0.45)
        if len(truth):
            best = rates.argmax(0)
            for j in range(len(truth)):
                live = (best == j) & (val > 0)
                w[live] /= max(1, live.sum() / 3) ** 0.48
        xs.append(x)
        ys.append(np.stack([val > 0, val >= 0.9], 1))
        ws.append(w)
    f = path(*job)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        f, ids=ids, x=np.concatenate(xs), y=np.concatenate(ys), w=np.concatenate(ws)
    )
    print(
        "Return training", job, len(ids), sum(map(len, xs)), np.concatenate(ys).sum(0), flush=True
    )


def jobs():
    return [("original", t) for a, t in dev.jobs() if a == "train"] + [
        ("detector", t) for t in roster.DEVELOPMENT["detector"][1]
    ]


def train():
    xs = []
    ys = []
    ws = []
    ids = []
    for job in jobs():
        with np.load(path(*job)) as f:
            xs.append(f["x"])
            ys.append(f["y"])
            ws.append(f["w"])
            ids.extend(f["ids"].tolist())
    if len(ids) != len(set(ids)) or set(ids) != set(
        roster.old.earlier.read(roster.OUT / "detector-fit.json")["trainingIds"]
    ):
        raise ValueError("Eave examples must use the detector training split")
    x, y, w = map(np.concatenate, (xs, ys, ws))
    weights = {}
    for j, k in enumerate(("match", "full")):
        pos = y[:, j]
        ww = w * np.where(pos, np.sqrt(w[~pos].sum() / w[pos].sum()), 1)
        for mine in (False, True):
            clf = HistGradientBoostingClassifier(
                max_iter=160 if mine else 80,
                max_leaf_nodes=19,
                max_depth=6,
                min_samples_leaf=26,
                learning_rate=0.06,
                l2_regularization=9,
                early_stopping=False,
                random_state=3753 + j,
            )
            with threadpool_limits(limits=4):
                clf.fit(x, pos, sample_weight=ww)
                if not mine:
                    ww *= np.where(pos, 1, 1 + 2.5 * clf.predict_proba(x)[:, 1])
                else:
                    head = fit.export(clf)
                    if not np.allclose(
                        clf.predict_proba(x[::103])[:, 1],
                        model.probabilities(x[::103], head),
                        atol=1e-6,
                    ):
                        raise ValueError("Eave selector export differs")
        weights.update({k + "_" + n: v for n, v in head.items()})
    fit.save_arrays(model.WEIGHTS, **weights)
    atomic_json(
        roster.OUT / "return-fit.json",
        dict(
            roofs=len(ids),
            options=len(x),
            positive=y.sum(0).tolist(),
            code=model.edge.digest(model.__file__),
            weights=model.edge.digest(model.WEIGHTS),
            roster=model.edge.digest(roster.OUT / "detector-fit.json"),
        ),
    )
    print("Return detector", len(ids), len(x), y.sum(0).tolist(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit"))
    arg = parser.parse_args()
    if (roster.OUT / "drawing-seal.json").exists():
        raise ValueError("Model already frozen")
    if arg.stage == "prepare":
        with ProcessPoolExecutor(8, initializer=roster.old.run.train.dev.init) as pool:
            list(pool.map(prepare, jobs()))
    else:
        train()
