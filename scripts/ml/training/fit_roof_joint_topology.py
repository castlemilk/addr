"""Train a roof-level ranker with separate measurements for faces, ridges, hips, valleys and apexes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .. import roof_joint_topology as model
from ..scene_training import atomic_json
from . import fit_valley_face_quality as last
from . import roof_joint_roster as roster
from .evaluate_roof_crests import point_distances
from .fit_valley_edge_routes import agreement, tube_fraction
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays
from .train_valley_branches import export

OUT, WORK = roster.OUT, roster.WORK
first = roster.prior.before.first
data = last.data


def objectives(ref, grid, g, graph):
    f = first.first.face_score(grid, first.first.ref_faces(graph), g)
    metrics = [[f["matched"], f["drawn"], f["marked"], f["iouSum"], f["marked"]]]
    for kind in model.TASKS[1:]:
        if kind == "apex":
            a = np.asarray(ref[kind]).reshape(-1, 2) * g
            b = np.asarray([p["point"] for p in graph["apexes"]]).reshape(-1, 2) * g
            hits = len(point_distances(a, b))
            metrics.append([hits, len(b), len(a), hits, len(a)])
            continue
        a = np.asarray(ref[kind]).reshape(-1, 2, 2) * g
        b = (
            np.asarray([r["points"] for r in graph["lines"] if r["kind"] == kind]).reshape(-1, 2, 2)
            * g
        )
        q = agreement(a, b)
        i, j = linear_sum_assignment((q >= 0.5) * (max(q.shape) + 1) + q, maximize=True)
        hits = int((q[i, j] >= 0.5).sum())
        norm_a = np.linalg.norm(a[:, 1] - a[:, 0], axis=1)
        norm_b = np.linalg.norm(b[:, 1] - b[:, 0], axis=1)
        cos = abs((a[:, 1] - a[:, 0]) @ (b[:, 1] - b[:, 0]).T) / np.maximum(
            1e-8, norm_a[:, None] * norm_b
        )
        covered = (tube_fraction(a, b) * (cos >= 0.96)).max(1, initial=0) @ norm_a
        metrics.append([hits, len(b), len(a), covered, norm_a.sum()])
    return np.asarray(metrics)


def quality(metrics):
    hit, drawn, marked, span, length = metrics.T
    f1 = (2 * hit + 0.45) / (drawn + marked + 0.45)
    return 0.76 * f1 + 0.24 * (span + 0.25) / (length + 0.25)


def path(job):
    a, t, i, _ = job
    return WORK / f"fit-{a}-{t}-{i}.json.gz"


def signature(job):
    return [
        model.DIGEST(p)
        for p in (
            model.__file__,
            model.physical.__file__,
            model.parent.CARD,
            data.cache_path(job),
            last.initial.batch_file(job),
            __file__,
        )
    ]


def prepare(job):
    area, t, _, ids = job
    out = path(job)
    sig = signature(job)
    if out.exists() and saved(out)["signature"] == sig:
        return
    parents = {q["id"]: q for q in saved(data.cache_path(job))["rows"]}
    bundle = saved(last.initial.batch_file(job))
    if bundle["source"] != last.initial.signature(job):
        raise ValueError("Previous valley model candidates changed")
    src = {q["id"]: q for q in bundle["rows"]}
    rows = []
    cut, heads = model.parent.parent.registered()
    for uid, im, roof, g, shift, tri in data.fit.layout.development_roofs(area, t, set(ids)):
        parent = parents[uid]
        if parent["input"] != first.old.run.batch.fingerprint(im, roof, g):
            raise ValueError("Unregistered training photograph")
        earlier, graph = parent["previous"], parent["graph"]
        opts = src[uid]["options"]
        p = model.parent.parent.probabilities(np.asarray(src[uid]["x"][: len(opts)]), heads)
        current = model.parent.parent.apply(
            graph, opts, p, model.parent.parent.select(opts, p, cut["rules"], graph, g), g
        )
        field = model.plane.field_model.infer(im, roof, g)
        baseline = model.parent.complete(im, roof, g, field, current, earlier)
        layouts = model.options(im, roof, g, field, baseline, earlier)
        truth = first.fit.labels.swiss_lines(tri, g, shift)
        grid = first.first.reference_grid(im, roof, g, shift, tri)
        grid = (grid[0][::2, ::2], grid[1][::2, ::2], grid[2][::2, ::2], grid[3], grid[4] * 2)
        metrics = np.stack([objectives(truth, grid, g, v[1]) for v in layouts])
        rows.append(
            dict(
                id=uid,
                families=[v[0] for v in layouts],
                metrics=metrics.round(5).tolist(),
                y=[quality(d).round(6).tolist() for d in metrics],
                x=model.features(layouts).round(7).tolist() if len(layouts) > 1 else None,
            )
        )
    if set(ids) != {r["id"] for r in rows}:
        raise ValueError("Missing training roofs")
    compressed(out, dict(signature=sig, rows=rows))
    print("Supervised", area, t, len(rows), sum(len(r["y"]) for r in rows), flush=True)


def read():
    train, cal = [], []
    for job in data.fit.batches():
        group = saved(path(job))
        if group["signature"] != signature(job):
            raise ValueError("Supervision changed")
        (cal if job[0] == "calibration" else train).extend(group["rows"])
    ids = ({r["id"] for r in train}, {r["id"] for r in cal})
    tests = {r["id"] for tile in saved(OUT / "footprints.json.gz").values() for r in tile}
    original = {r["id"] for r in saved(roster.prior.OUT / "drawings.json.gz")}
    if ids != data.fit.sources() or ids[0] & ids[1] or (ids[0] | ids[1]) & (tests | original):
        raise ValueError("Physical roofs must be disjoint")
    return train, cal, ids


def fit():
    train, cal, ids = read()
    repairs = saved(roster.prior.OUT / "fitting-face-repairs.json.gz")
    targeted = {r["id"] for r in repairs}
    if targeted - ids[0]:
        raise ValueError("Repair evidence outside training")
    rows = [r for r in train if r["x"]]
    x = np.concatenate([r["x"] for r in rows])
    y = np.concatenate([np.asarray(r["y"]) - r["y"][0] for r in rows])
    w = np.concatenate(
        [
            np.full(len(r["y"]), (1.5 if r["id"] in targeted else 1.0) / len(r["y"]) ** 0.5)
            for r in rows
        ]
    )
    weights = {}
    heads = []
    for i, key in enumerate(model.TASKS):
        tree = HistGradientBoostingRegressor(
            max_iter=120,
            max_leaf_nodes=14,
            max_depth=5,
            learning_rate=0.06,
            min_samples_leaf=24,
            l2_regularization=9,
            early_stopping=False,
            random_state=4001 + i,
        )
        with threadpool_limits(limits=3):
            tree.fit(x, y[:, i], sample_weight=w / w.mean())
            head = export(tree)
            if not np.allclose(
                tree.predict(x[::61]), model.plane.rank.tree_scores(x[::61], head), atol=1e-6
            ):
                raise ValueError("Export changed joint predictions")
        heads.append(head)
        weights.update({key + "_" + k: v for k, v in head.items()})
    predictions = [
        np.column_stack([model.plane.rank.tree_scores(np.asarray(r["x"]), h) for h in heads])
        if r["x"]
        else np.zeros((1, 5))
        for r in cal
    ]
    actual = [np.asarray(r["metrics"]) for r in cal]
    base = np.sum([a[0] for a in actual], axis=0)

    def f1(a):
        return 2 * a[:, 0] / np.maximum(1, a[:, 1] + a[:, 2])

    def performance(a):
        return 0.78 * f1(a) + 0.22 * a[:, 3] / np.maximum(1, a[:, 4])

    trials = []
    for mix in (
        [0.3, 0.20, 0.16, 0.19, 0.15],
        [0.26, 0.18, 0.16, 0.21, 0.19],
        [0.22, 0.17, 0.15, 0.30, 0.16],
        [0.34, 0.16, 0.14, 0.14, 0.22],
        [0.20, 0.22, 0.20, 0.15, 0.23],
    ):
        for margin, loss in product(
            (0.0, 0.015, 0.03, 0.05, 0.08, 0.12), (0.025, 0.055, 0.09, 0.16, 0.30, 0.65)
        ):
            rule = dict(weights=mix, margin=margin, maxTaskLoss=loss)
            picks = [model.choose(p, rule) for p in predictions]
            after = np.sum([a[j] for a, j in zip(actual, picks, strict=True)], axis=0)
            delta = performance(after) - performance(base)
            # Prefer balanced gains; a large gain on faces alone cannot conceal
            # a regression on valleys or apexes.
            balanced = float(np.mean(delta) + 0.38 * np.min(delta))
            trials.append(
                dict(
                    policy=rule,
                    score=balanced,
                    changes=sum(j > 0 for j in picks),
                    delta=delta.tolist(),
                    after=after.tolist(),
                )
            )
    active = [q for q in trials if q["changes"] > 0]
    eligible = [q for q in active if min(q["delta"]) >= -0.0001]
    best = max(eligible or active or trials, key=lambda q: q["score"])
    ablation = dict(weights=[1.0, 0.0, 0.0, 0.0, 0.0], margin=best["policy"]["margin"])
    save_arrays(model.WEIGHTS, **weights)
    atomic_json(
        model.CARD,
        dict(
            version=model.VERSION, sha256=model.identity(), policy=best["policy"], faceOnly=ablation
        ),
    )
    atomic_json(
        OUT / "training.json",
        dict(
            trainingIds=sorted(ids[0]),
            validationIds=sorted(ids[1]),
            layouts=sum(len(r["y"]) for r in train),
            validationLayouts=sum(len(r["y"]) for r in cal),
            referenceRepairs=len(repairs),
            repairRoofs=len(targeted),
            tasks=model.TASKS,
            base=base.tolist(),
            selection=best,
            faceOnly=ablation,
            trials=trials,
            trainer=model.DIGEST(__file__),
        ),
    )
    print("Fitted", len(train), "roofs", best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit"))
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if args.stage == "fit":
        fit()
    else:
        with ProcessPoolExecutor(args.workers, initializer=first.old.run.train.dev.init) as pool:
            list(pool.map(prepare, data.fit.batches()))
