"""Train full gable ridge ranking and test short ridge bearings on separate survey buildings."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from .. import roof_fold_refinement as model
from .. import roof_gable_ridge_fit as gable
from .. import roof_hipped_ridge_alignment as cap
from ..scene_training import atomic_json
from . import fit_roof_fold_refinement as fit
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays
from .train_valley_branches import matching

OUT, WORK = fit.OUT, fit.WORK
EXTRA = model.WEIGHTS.with_name("roof-fold-refinement-v46-gables.npz")


def cap_controls(obs, ref, fold):
    graph = {"lines": [dict(kind=k, points=p) for k in model.KINDS for p in ref[k]]}
    result = []
    g = obs.g
    for a, b, _eave, u, n, _, _width, _ in cap.cap_groups(graph["lines"], obs.roof, g):
        for an, bn, axis in (
            (0, 0, 0),
            (0.38, -0.12, 0.16),
            (-0.36, 0.15, -0.24),
            (0.16, -0.40, 0.21),
            (-0.2, 0.48, 0.14),
        ):
            tie = {
                model.geometry.key(a): a + (an * u + axis * n) / g,
                model.geometry.key(b): b + (bn * u - 0.6 * axis * n) / g,
            }
            old = np.stack(list(tie.values()))
            truth = np.stack([a, b])
            d = np.linalg.norm(old - truth, axis=1).mean() * g
            setup = {
                "lines": [
                    {**q, "points": [tie.get(model.geometry.key(x), x) for x in q["points"]]}
                    for q in graph["lines"]
                ]
            }
            proposals = cap.proposals(obs, setup, fold)
            valid = [(s, m) for s, m in proposals if all(model.geometry.key(x) in m for x in old)]
            if valid:
                s, m = valid[0]
                dst = np.stack([m[model.geometry.key(x)] for x in old])
                result.append([s, d, np.linalg.norm(dst - truth, axis=1).mean() * g])
            else:
                result.append([0.0, d, d])
    return result


def prepare(job):
    a, t, i, _ = job
    split = "calibration" if a == "calibration" else "train"
    rows = []
    samples = {}
    orig = {r["id"]: r for r in saved(fit.prev.fit.dev.path(job))["rows"]}
    tile = fit.prev.fit.roster.tile_surface(t)
    heads = model.load_heads(model.DIGEST(model.WEIGHTS))
    for ctx in saved(WORK / "development" / f"{a}-{t}-{i}.json.gz"):
        if "aerial" not in ctx:
            continue
        s = fit.context(orig[ctx["id"]], tile)
        roof, g, _, surface, ref = s
        with Image.open(fit.prev.fit.dev.WORK / "training-photos" / (ctx["id"] + ".png")) as im:
            for mode, src in zip(fit.MODES, (None, surface), strict=True):
                if mode not in ctx:
                    continue
                base = ctx[mode]
                obs, m, h = model.inputs(im, roof, g, src, heads)
                controls = cap_controls(obs, ref, h["fold"])
                item = dict(id=ctx["id"], mode=mode, split=split, controls=controls)
                if controls or split == "calibration":
                    rows.append(item)
                data = gable.proposals(obs, h["fold"])
                if data is None:
                    continue
                p, x = data
                truth = ref["ridge"]
                valid = matching(truth * g, p * g).any(0)
                u = p[:, 1] - p[:, 0]
                u /= np.linalg.norm(u, axis=1)[:, None]
                stations = p[:, :1] + np.linspace(0.025, 0.975, 15)[None, :, None] * (
                    p[:, 1:] - p[:, :1]
                )
                cover = (
                    fit.prev.fit.labels(stations.reshape(-1, 2), np.repeat(u, 15, axis=0), truth, g)
                    .reshape(len(p), 15)
                    .mean(1)
                )
                y = 0.65 * valid + 0.35 * cover
                if split == "train":
                    samples.setdefault(mode, []).append(np.column_stack([x, y]).astype("f4"))
                elif not base["lines"] and len(base["roofFaces"]) == 1:
                    item.update(x=x.tolist(), points=p.tolist(), g=g)
    dst = WORK / "development"
    np.savez_compressed(
        dst / f"gable-{a}-{t}-{i}.npz", **{k: np.concatenate(v) for k, v in samples.items()}
    )
    compressed(dst / f"gable-{a}-{t}-{i}.json.gz", rows)
    print(a, t, i, len(rows), flush=True)


def fit_heads():
    weights = {}
    counts = {}
    for mode in fit.MODES:
        arrays = []
        for a, t, i, _ in fit.prev.fit.dev.batches():
            if a == "calibration":
                continue
            with np.load(WORK / "development" / f"gable-{a}-{t}-{i}.npz") as data:
                if mode in data:
                    arrays.append(data[mode])
        xy = np.concatenate(arrays)
        x, y = xy[:, :-1], xy[:, -1]
        mean = x.mean(0, dtype="f8")
        std = x.std(0, dtype="f8").clip(0.015)
        clf = MLPRegressor(
            hidden_layer_sizes=(24,),
            activation="tanh",
            alpha=0.2,
            early_stopping=True,
            validation_fraction=0.15,
            max_iter=100,
            random_state=464,
            learning_rate_init=0.0015,
        )
        with threadpool_limits(1):
            clf.fit(np.clip((x - mean) / std, -6, 6), y)
        params = dict(
            mean=mean,
            scale=std,
            linear=clf.coefs_[0],
            bias=clf.intercepts_[0],
            out=clf.coefs_[1],
            offset=clf.intercepts_[1],
        )
        weights.update({mode + "_" + k: v for k, v in params.items()})
        counts[mode] = dict(examples=len(y), matched=int((y >= 0.65).sum()))
    save_arrays(EXTRA, **weights)
    atomic_json(
        OUT / "gable-training.json",
        dict(evidence=counts, training=model.DIGEST(OUT / "training.json")),
    )


def dropped(obs, base, role):
    opts = model.evidence.spans(base, obs.g)
    if not opts:
        return []
    x = model.evidence.edge_context(obs, base, opts)
    s = model.evidence.evaluate_head(x, role).clip(0, 1)
    return [
        (float(v.max()), q["id"]) for (_, _, _, q), v in zip(opts, s, strict=True) if q is not None
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("data", "fit"))
    if p.parse_args().stage == "data":
        with ProcessPoolExecutor(5, initializer=fit.prev.fit.roster.init) as pool:
            list(pool.map(prepare, fit.prev.fit.dev.batches()))
    else:
        fit_heads()
