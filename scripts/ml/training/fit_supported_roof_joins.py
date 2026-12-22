"""Fit a roof-level choice between physically connected layouts using independent survey roofs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from zipfile import BadZipFile

import numpy as np
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .. import roof_join_network as model
from ..scene_training import atomic_json
from . import fit_roof_plane_network as first
from . import roof_plane_roster as roster
from .train_fold_retrace import save_arrays
from .train_valley_branches import export

OUT = roster.OUT / "joined"
WORK = roster.WORK / "joined"


def grade(graph, ref, g, grid):
    f = first.old.run.old.first.face_score(grid, first.old.run.old.first.ref_faces(graph), g)
    face = 2 * f["iouSum"] / max(1, f["marked"] + f["drawn"])
    scores = first.old.run.old.first.measure_folds(ref, graph, g, True)
    weighted = [(face, 0.36)]
    for kind, weight in (("ridge", 0.19), ("hip", 0.13), ("valley", 0.27), ("apex", 0.05)):
        d = scores[kind]
        if d["drawn"] + d["marked"] == 0:
            continue
        quality = 2 * d["matched"] / (d["drawn"] + d["marked"])
        if kind != "apex" and d["markedM"]:
            quality = 0.72 * quality + 0.28 * d["coveredM"] / d["markedM"]
        weighted.append((quality, weight))
    s, w = zip(*weighted, strict=True)
    return np.average(s, weights=w)


def training_batches(area, tile):
    ids = sorted(roster.prior.data.base(area, tile))
    return [(area, tile, tuple(ids[i : i + 32]), i // 32) for i in range(0, len(ids), 32)]


def batch_path(area, tile, index):
    return WORK / "supervised" / f"{area}-{tile}-{index}.npz"


def signature():
    return (
        model.DIGEST(model.__file__),
        model.DIGEST(__file__),
        model.DIGEST(model.plane.CARD),
        model.DIGEST(model.aerial.CARD),
        model.DIGEST(model.measured.CARD),
    )


def development_roofs(area, t, selected):
    originals = {}
    if area in roster.TRAIN:
        shapes = roster.saved(roster.files(area)[2])[t]
        originals = {q["id"]: Polygon(q["ring"], q["holes"]) for q in shapes if q["id"] in selected}
    for uid, im, surveyed, g, shift, tri in first.physical_references(area, t):
        if uid not in selected:
            continue
        # Survey unions may enumerate an identical outline from a different
        # corner. The parent was run on the exact stored exterior and holes.
        roof = originals.get(uid, surveyed)
        if not roof.equals(surveyed) or roof.hausdorff_distance(surveyed) > 1e-9:
            raise ValueError(f"Development outline registration changed for {uid}")
        yield uid, im, roof, g, shift, tri


def features(job):
    area, t, selected, index = job
    path = batch_path(area, t, index)
    path.parent.mkdir(parents=True, exist_ok=True)
    sig = signature()
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as data:
                if (
                    tuple(data["signature"]) == sig
                    and set(data["uid"]) == set(selected)
                    and len(data["x"]) == len(data["y"]) == 10 * len(selected)
                ):
                    return
        except (OSError, ValueError, KeyError, BadZipFile):
            pass
    rows = []
    height, cell, ties = roster.surface(area, t)
    bases = roster.prior.data.base(area, t)
    for uid, im, roof, g, shift, tri in development_roofs(area, t, set(selected)):
        grid = first.old.run.old.first.reference_grid(im, roof, g, shift, tri)
        grid = (grid[0][::2, ::2], grid[1][::2, ::2], grid[2][::2, ::2], grid[3], grid[4] * 2)
        truth = first.labels.swiss_lines(tri, g, shift)
        previous = bases[uid]
        if previous["input"] != first.old.run.batch.fingerprint(im, roof, g):
            raise ValueError("Different trained parent image")
        b = previous["base"]
        rgb = model.aerial.compute(im, roof, g, b, previous["candidates"])
        origin = roster.prior.grid_origin(ties[uid], roof, g, cell)
        # Produce the training input through inference. The older classifier's
        # fitting matrices also contain synthetic offsets around labelled lines.
        dsm = model.measured.predict(b, roof, g, height, origin, cell, previous["candidates"])
        field = model.plane.field_model.infer(im, roof, g)
        for surface, parent in (
            (None, rgb),
            ((height, roster.prior.grid_origin(ties[uid], roof, g, cell), cell), dsm),
        ):
            plane_graph = model.plane.predict(im, roof, g, surface=surface, field=field)
            opts, features = model.options(roof, g, parent, plane_graph, field, surface is not None)
            ys = [grade(graph, truth, g, grid) for _, graph in opts]
            for x, y in zip(features, ys, strict=True):
                rows.append((uid, surface is not None, x, y))
    uid, mode, xx, y = zip(*rows, strict=True)
    if set(uid) != set(selected) or len(rows) != 10 * len(selected):
        raise ValueError("Incomplete building batch")
    save_arrays(path, uid=uid, mode=mode, x=xx, y=y, signature=sig)
    print("Supervised", area, t, index, len(selected), flush=True)


def read(areas):
    groups = {}
    sig = signature()
    for area in areas:
        for _, t in roster.jobs(area):
            for _, _, selected, index in training_batches(area, t):
                with np.load(batch_path(area, t, index), allow_pickle=False) as data:
                    if tuple(data["signature"]) != sig or set(data["uid"]) != set(selected):
                        raise ValueError("Training material differs")
                    for k in ("uid", "mode", "x", "y"):
                        groups.setdefault(k, []).append(data[k])
    return {k: np.concatenate(v) for k, v in groups.items()}


def fit():
    train, cal = read(roster.TRAIN), read(["calibration"])
    prior = json.loads((roster.OUT / "training.json").read_bytes())
    ids = sorted(set(train["uid"]))
    valids = sorted(set(cal["uid"]))
    further = {
        q["id"] for block in roster.saved(OUT / "footprints.json.gz").values() for q in block
    }
    if (
        ids != prior["trainIds"]
        or valids != prior["validationIds"]
        or (set(ids) | set(valids)) & further
    ):
        raise ValueError("Building split differs")

    def groups(data):
        return [
            np.where((data["uid"] == u) & (data["mode"] == m))[0]
            for u, m in sorted(set(zip(data["uid"], data["mode"], strict=True)))
        ]

    fit_groups, valid_groups = groups(train), groups(cal)
    relative = train["y"].copy()
    for ix in fit_groups:
        relative[ix] += 0.5 - relative[ix].mean()
    best = -np.inf
    trials = []
    for n, steps, center in (
        (9, 90, 0.7),
        (15, 160, 0.7),
        (23, 185, 0.7),
        (15, 160, 0),
        (23, 185, 1.0),
    ):
        target = (1 - center) * train["y"] + center * relative
        estimator = HistGradientBoostingRegressor(
            max_leaf_nodes=n,
            max_iter=steps,
            max_depth=5,
            min_samples_leaf=28,
            learning_rate=0.065,
            l2_regularization=7,
            early_stopping=False,
            random_state=38101,
        )
        with threadpool_limits(limits=3):
            estimator.fit(train["x"], target)
            predictions = estimator.predict(cal["x"])
        choices = [ix[np.argmax(predictions[ix])] for ix in valid_groups]
        quality = float(cal["y"][choices].mean())
        trials.append(
            dict(leaves=n, steps=steps, withinRoofCentering=center, validationQuality=quality)
        )
        if quality > best:
            weights = export(estimator)
            if not np.allclose(
                predictions[::61], model.plane.rank.tree_scores(cal["x"][::61], weights), atol=1e-6
            ):
                raise ValueError("Exported inference differs")
            best = quality
            winner = trials[-1]
    save_arrays(model.WEIGHTS, **weights)
    atomic_json(
        model.CARD,
        dict(
            version=model.VERSION,
            sha256=model.identity(),
            validation=winner,
            trainingRoofs=len(ids),
            validationRoofs=len(valids),
        ),
    )
    atomic_json(
        OUT / "training.json",
        dict(
            trainIds=ids,
            validationIds=valids,
            trainingLayouts=len(train["x"]),
            calibrationLayouts=len(cal["x"]),
            trials=trials,
            selected=winner,
            code=model.DIGEST(__file__),
        ),
    )
    print("Fitted", len(ids), "buildings", len(train["x"]), "connected layouts", winner, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "fit"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    if a.stage == "fit":
        fit()
    else:
        with ProcessPoolExecutor(a.workers, initializer=first.old.run.train.dev.init) as pool:
            list(
                pool.map(
                    features,
                    [
                        batch
                        for area in (*roster.TRAIN, "calibration")
                        for _, tile in roster.jobs(area)
                        for batch in training_batches(area, tile)
                    ],
                )
            )
