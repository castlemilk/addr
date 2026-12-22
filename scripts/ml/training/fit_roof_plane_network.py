"""Learn to rank complete continuous roof surfaces using independent surveyed development buildings."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .. import roof_plane_network as model
from ..scene_training import atomic_json
from . import roof_plane_roster as roster
from .train_fold_retrace import save_arrays
from .train_valley_branches import export

old = roster.previous.old
labels = old.run.old.prior.data.labels
digest = roster.previous.fit.DIGEST


def physical_references(area, t):
    if area not in (*roster.TRAIN, "calibration"):
        raise ValueError("Only development roofs can supply training targets")
    if area == "calibration":
        folder, spec = labels.crests.bern_sets()[t]
        ids = roster.prior.data.dev.splits()["validation"]
    else:
        folder, manifest, shapes = roster.files(area)
        spec = json.loads(manifest.read_bytes())["tiles"][t]
        ids = {q["id"] for q in roster.saved(shapes)[t]}
    for row in labels.crests.registered_roofs(folder, t, spec):
        if row[0] in ids:
            yield row


def target_samples(e, grid, truth):
    xy, valid, regions, _, _ = grid
    src = e.xy / e.g + e.origin
    ix = np.rint((src - xy[0, 0]) / (xy[1, 1] - xy[0, 0])).astype(int)
    ix = np.clip(ix, 0, np.array(valid.shape[::-1]) - 1)
    refs = regions[ix[:, 1], ix[:, 0]]
    marked = []
    for kind in ("ridge", "hip", "valley"):
        samples = []
        for p in np.asarray(truth[kind]).reshape(-1, 2, 2):
            a, b = (p - e.origin) * e.g
            samples.extend(np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.38) + 1)))
        marked.append(np.asarray(samples).reshape(-1, 2))
    return refs, marked


def quality(ids, points, kinds, target):
    refs, marked = target
    valid = refs >= 0
    if not valid.any():
        return None
    _, a = np.unique(refs[valid], return_inverse=True)
    _, b = np.unique(ids[valid], return_inverse=True)
    count = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(count, (a, b), 1)
    iou = count / (count.sum(0)[None, :] + count.sum(1)[:, None] - count)
    ri, ci = linear_sum_assignment(iou, maximize=True)
    face = 2 * iou[ri, ci].sum() / sum(iou.shape)
    fold = []
    for i, reference in enumerate(marked):
        pred = points[kinds == i]
        if not len(reference) and not len(pred):
            continue
        if not len(reference) or not len(pred):
            fold.append((i, 0.0))
            continue
        # Reward both a surveyed join covered end-to-end and an economical drawing.
        precision = np.maximum(0, 1 - cKDTree(reference).query(pred)[0] / 1.1).mean()
        recall = np.maximum(0, 1 - cKDTree(pred).query(reference)[0] / 1.1).mean()
        fold.append((i, 2 * precision * recall / max(1e-9, precision + recall)))
    total = (
        np.average([s for _, s in fold], weights=[1.4 if k == 2 else 1 for k, _ in fold])
        if fold
        else 1.0
    )
    return 0.58 * face + 0.42 * total


def features(job):
    area, t = job
    height, cell, ties = roster.surface(area, t)
    rows = []
    for uid, im, roof, g, shift, tri in physical_references(area, t):
        grid = old.run.old.first.reference_grid(im, roof, g, shift, tri)
        truth = labels.swiss_lines(tri, g, shift)
        field = model.field_model.infer(im, roof, g)
        for surface in (None, (height, roster.prior.grid_origin(ties[uid], roof, g, cell), cell)):
            e = model.evidence(field, roof, g, surface)
            target = target_samples(e, grid, truth)
            options = list(model.candidates(e))
            inputs = model.layout_features(np.stack([option[3] for option in options]))
            for option, features in zip(options, inputs, strict=True):
                fam, _, _, _, ids, points, kinds = option
                y = quality(ids, points, kinds, target)
                if y is not None:
                    rows.append((uid, surface is not None, fam, features, y))
    if not rows:
        raise ValueError(f"No supervised layouts on {job}")
    uid, mode, fam, x, y = zip(*rows, strict=True)
    np.savez_compressed(
        roster.WORK / f"learn-{area}-{t}.npz",
        uid=uid,
        mode=mode,
        family=fam,
        x=x,
        y=y,
        trainer=digest(__file__),
        network=digest(model.__file__),
    )
    print(area, t, len(set(uid)), len(y), flush=True)


def read(areas):
    out = {}
    for area in areas:
        for _, t in roster.jobs(area):
            with np.load(roster.WORK / f"learn-{area}-{t}.npz", allow_pickle=False) as f:
                if str(f["trainer"]) != digest(__file__) or str(f["network"]) != digest(
                    model.__file__
                ):
                    raise ValueError("Development features changed")
                for k in ("uid", "mode", "family", "x", "y"):
                    out.setdefault(k, []).append(f[k])
    return {k: np.concatenate(v) for k, v in out.items()}


def fit():
    train, cal = read(roster.TRAIN), read(["calibration"])
    train_ids, cal_ids = set(train["uid"]), set(cal["uid"])
    held = {u for _, u in roster.previous.drawings()} | {
        r["id"] for block in roster.saved(roster.SHAPES).values() for r in block
    }
    if train_ids & cal_ids or (train_ids | cal_ids) & held:
        raise ValueError("Roof identity leakage")

    def masks(data):
        return [
            np.where((data["uid"] == u) & (data["mode"] == m))[0]
            for u, m in sorted(set(zip(data["uid"], data["mode"], strict=True)))
        ]

    training = masks(train)
    validation = masks(cal)
    w = np.ones(len(train["uid"]))
    for indices in training:
        w[indices] = 1 / len(indices)
    w /= w.mean()
    records = []
    best = -np.inf
    relative_target = train["y"].copy()
    for indices in training:
        relative_target[indices] += 0.5 - train["y"][indices].mean()
    for nodes, steps, centering in (
        (9, 110, 0.0),
        (17, 150, 0.0),
        (25, 195, 0.0),
        (17, 150, 0.65),
        (25, 195, 0.65),
        (25, 195, 1.0),
    ):
        target = (1 - centering) * train["y"] + centering * relative_target
        clf = HistGradientBoostingRegressor(
            max_leaf_nodes=nodes,
            max_iter=steps,
            max_depth=6,
            learning_rate=0.07,
            l2_regularization=6,
            min_samples_leaf=26,
            early_stopping=False,
            random_state=3801,
        )
        with threadpool_limits(limits=3):
            clf.fit(train["x"], target, sample_weight=w)
            pred = clf.predict(cal["x"])
        selected = [int(ix[pred[ix].argmax()]) for ix in validation]
        score = float(cal["y"][selected].mean())
        records.append(
            dict(
                leaves=nodes,
                iterations=steps,
                withinRoofCentering=centering,
                validationQuality=score,
            )
        )
        if score > best:
            best = score
            weights = export(clf)
            if not np.allclose(
                model.rank.tree_scores(cal["x"][::50], weights), pred[::50], atol=1e-6
            ):
                raise ValueError("Exported model predictions differ")
            winner = records[-1]
    save_arrays(model.WEIGHTS, **weights)
    atomic_json(
        model.CARD,
        dict(
            version=model.VERSION,
            sha256=model.identity(),
            trainingRoofs=len(train_ids),
            calibrationRoofs=len(cal_ids),
            objective="Whole-roof face overlap and two-way typed crease length",
            validation=winner,
        ),
    )
    atomic_json(
        roster.OUT / "training.json",
        dict(
            trainIds=sorted(train_ids),
            validationIds=sorted(cal_ids),
            trainingLayouts=len(w),
            calibrationLayouts=len(cal["y"]),
            checkpoints=records,
            selected=winner,
            trainer=digest(__file__),
        ),
    )
    print(
        "Fitted",
        len(train_ids),
        "roofs",
        len(w),
        "complete layouts;",
        len(cal_ids),
        "validation roofs",
        winner,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "fit", "smoke"))
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    jobs = [j for area in (*roster.TRAIN, "calibration") for j in roster.jobs(area)]
    if a.stage == "fit":
        fit()
    elif a.stage == "smoke":
        features(jobs[0])
    else:
        with ProcessPoolExecutor(a.workers, initializer=old.run.train.dev.init) as pool:
            list(pool.map(features, jobs))
