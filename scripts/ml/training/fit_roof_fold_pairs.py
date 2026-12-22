"""Fit which member of a close same-role pair can be removed without losing a surveyed crease."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from .. import roof_fold_refinement as model
from ..scene_training import atomic_json
from . import calibrate_roof_fold_refinement as cal
from . import fit_roof_fold_refinement as fit
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays


def develop(job):
    a, t, i, _ = job
    raw = {q["id"]: q for q in saved(fit.prev.fit.dev.path(job))["rows"]}
    tile = fit.prev.fit.roster.tile_surface(t)
    ws = model.load_heads(model.DIGEST(model.WEIGHTS))
    rows = []
    for r in saved(fit.WORK / "development" / f"{a}-{t}-{i}.json.gz"):
        modes = [mode for mode in fit.MODES if mode in r and model.pairs.pairs(r[mode], r["g"])]
        if not modes:
            continue
        roof, g, _, surface, ref = fit.context(raw[r["id"]], tile)
        with Image.open(fit.prev.fit.dev.WORK / "training-photos" / (r["id"] + ".png")) as im:
            for mode in modes:
                gr = r[mode]
                obs, _, h = model.inputs(im, roof, g, surface if mode == "measured" else None, ws)
                orig = cal.metrics(gr, ref, g)
                for j, _other, x in model.pairs.inputs(obs, gr, h["fold"]):
                    sub = {**gr, "lines": gr["lines"][:j] + gr["lines"][j + 1 :]}
                    d = cal.metrics(sub, ref, g) - orig
                    # Count retaining the marked length as well as the one-to-one match.
                    y = float(d[0] >= 0 and d[3] >= 0) * np.clip(1.0 + d[2] / 0.45, 0.0, 1.0)
                    rows.append(dict(id=r["id"], mode=mode, x=x, y=y))
    compressed(fit.WORK / f"pair-{a}-{t}-{i}.json.gz", rows)


def main():
    jobs = [j for j in fit.prev.fit.dev.batches() if j[0] != "calibration"]
    with ProcessPoolExecutor(5, initializer=fit.prev.fit.roster.init) as pool:
        list(pool.map(develop, jobs))
    sample = [r for p in fit.WORK.glob("pair-*.json.gz") for r in saved(p)]
    weights = {}
    book = {}
    for mode in fit.MODES:
        rr = [r for r in sample if r["mode"] == mode]
        x = np.array([r["x"] for r in rr])
        y = np.array([r["y"] for r in rr])
        mean = x.mean(0)
        std = x.std(0).clip(0.03)
        net = MLPRegressor(
            hidden_layer_sizes=(8,),
            activation="tanh",
            alpha=0.8,
            solver="lbfgs",
            random_state=469,
            max_iter=280,
        )
        with threadpool_limits(1):
            net.fit(np.clip((x - mean) / std, -6, 6), y)
        params = dict(
            mean=mean,
            scale=std,
            linear=net.coefs_[0],
            bias=net.intercepts_[0],
            out=net.coefs_[1],
            offset=net.intercepts_[1],
        )
        weights.update({mode + "_" + k: v for k, v in params.items()})
        book[mode] = dict(examples=len(y), roofs=len({r["id"] for r in rr}))
    save_arrays(model.PAIR_WEIGHTS, **weights)
    atomic_json(
        fit.OUT / "pair-training.json",
        dict(samples=book, training=model.DIGEST(fit.OUT / "training.json")),
    )


if __name__ == "__main__":
    main()
