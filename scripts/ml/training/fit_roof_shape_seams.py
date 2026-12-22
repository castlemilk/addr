"""Calibrate each aerial boundary role against exact, physically separate surveyed creases."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_shape_model as model
from .. import roof_shape_seams as seams
from ..scene_training import atomic_json
from . import fit_roof_shapes as build
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays
from .train_valley_branches import matching

OUT, WORK = build.OUT, build.WORK


def packet(job):
    a, t, i, _ = job
    tr = json.loads((OUT / "image-training.json").read_bytes())
    used = set(tr["imageIds"] + tr["epochSelectionIds"])
    original = {r["id"]: r for r in saved(build.fit.prev.fit.dev.path(job))["rows"]}
    tile = build.fit.prev.fit.roster.tile_surface(t)
    output = []
    for r in saved(build.source(job)):
        if r["id"] in used or "aerial" not in r:
            continue
        roof, g, _, _, ref = build.fit.context(original[r["id"]], tile)
        with Image.open(build.fit.prev.fit.dev.WORK / "training-photos" / (r["id"] + ".png")) as im:
            base = model.previous.revise(im, roof, g, r["aerial"])
            records, x = seams.records(im, roof, g, base, tr["onnx"])
        if len(records):
            ps = np.array([q["points"] for q in records]) * g
            truth = np.column_stack([matching(ref[k] * g, ps).any(0) for k in seams.ev.KINDS])
            y = np.column_stack([truth, ~truth.any(1)]).astype(float)
        else:
            y = np.empty((0, 4))
        output.append(
            dict(
                id=r["id"],
                split=r["split"],
                x=np.asarray(x).tolist(),
                y=y.tolist(),
                records=records,
                base=build.dev.compact(base),
                g=g,
                ref=r["ref"],
            )
        )
    compressed(WORK / "seam-data" / f"{a}-{t}-{i}.json.gz", output)


def train():
    rows = [
        r
        for j in build.fit.prev.fit.dev.batches()
        for r in saved(WORK / "seam-data" / f"{j[0]}-{j[1]}-{j[2]}.json.gz")
    ]
    tr = [r for r in rows if r["split"] == "train"]
    ca = [r for r in rows if r["split"] == "calibration"]
    image = json.loads((OUT / "image-training.json").read_bytes())
    ids = {r["id"] for r in rows}
    if len(ids) != len(rows) or ids.intersection(image["imageIds"] + image["epochSelectionIds"]):
        raise ValueError("Seam features reused an image-fitting roof")
    x = np.array([x for r in tr for x in r["x"]])
    y = np.array([y for r in tr for y in r["y"]])
    weight = [1 / np.sqrt(len(r["x"])) for r in tr for _ in r["x"]]
    forest = ExtraTreesRegressor(
        n_estimators=128,
        max_depth=14,
        min_samples_leaf=3,
        max_features=0.78,
        random_state=4774,
        n_jobs=2,
    )
    forest.fit(x, y, sample_weight=weight)
    head = build.arrays(forest)
    np.testing.assert_allclose(model.estimates(x[::13], head), forest.predict(x[::13]), atol=1e-8)
    save_arrays(seams.WEIGHTS, **head)
    cases = []
    for r in ca:
        choices = seams.possibilities(r["records"], model.estimates(r["x"], head)) if r["x"] else []
        old = build.dev.metrics(r["base"], r["ref"], r["g"])
        cases.append((r, choices, old))
    book = {}
    policy = {}
    keys = [a + "-" + b for a, b in product(("add", "change", "drop"), seams.ev.KINDS)]
    for key in keys:
        # Compute each unique set of edits only once, retaining one vote per physical roof.
        best = None
        relevant = [
            (r, [o for o in opts if o[0] == key], old)
            for r, opts, old in cases
            if any(o[0] == key for o in opts)
        ]
        cache = {}
        for confidence, gap in product(
            (0.10, 0.17, 0.24, 0.30, 0.34, 0.42, 0.51, 0.61, 0.70, 0.78, 0.86, 0.92, 0.965),
            (0.02, 0.06, 0.17, 0.30, 0.46),
        ):
            delta = np.zeros(4)
            n = 0
            improved = 0
            for r, opts, old in relevant:
                subset = tuple(
                    i for i, (_, s, m, _) in enumerate(opts) if s >= confidence and m >= gap
                )
                if not subset:
                    continue
                ck = (r["id"], subset)
                if ck not in cache:
                    gr = seams.apply(r["base"], [opts[i] for i in subset], {key: [0, -1]})
                    cache[ck] = build.dev.metrics(gr, r["ref"], r["g"]) - old
                d = cache[ck]
                delta += d
                n += 1
                improved += int(model.merit(d) > 0)
            hit, fp, length, full = delta
            good = (
                (hit >= 0 and length >= -0.20 and full >= 0 and fp <= -2)
                if key.startswith("drop")
                else (hit >= 2 and fp <= 0.45 * hit and length > 0 and full >= 0)
            )
            if not good or n < 4 or improved < 3:
                continue
            rank = (float(model.merit(delta)), confidence, gap)
            if best is None or rank > best[0]:
                best = rank, delta, n, improved
        policy[key] = None if best is None else list(best[0][1:])
        book[key] = (
            dict(roofs=best[2], improving=best[3], delta=best[1].tolist())
            if best
            else dict(roofs=0)
        )
    total = np.zeros(4)
    n = 0
    for r, opts, old in cases:
        graph = seams.apply(r["base"], opts, policy)
        if graph is not r["base"]:
            n += 1
            total += build.dev.metrics(graph, r["ref"], r["g"]) - old
    atomic_json(
        OUT / "seam-selection.json",
        dict(
            policy=policy,
            results=book,
            selected=n,
            delta=total.tolist(),
            trainingIds=sorted(r["id"] for r in tr),
            calibrationIds=sorted(r["id"] for r in ca),
            trainingLines=len(y),
        ),
    )
    whole = json.loads((OUT / "training.json").read_bytes())
    imagetop = json.loads((OUT / "image-selection.json").read_bytes())
    atomic_json(
        model.CARD,
        dict(
            version=model.VERSION,
            sha256=model.signature(),
            policy=whole["policy"],
            imagePolicy=imagetop["policy"],
            seamPolicy=policy,
            training=model.DIGEST(OUT / "training.json"),
            imageTraining=model.DIGEST(OUT / "image-training.json"),
            imageSelection=model.DIGEST(OUT / "image-selection.json"),
            seamSelection=model.DIGEST(OUT / "seam-selection.json"),
        ),
    )
    print("Boundary policies", policy, n, total.tolist(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("data", "fit"))
    if p.parse_args().stage == "data":
        with ProcessPoolExecutor(5, initializer=build.fit.prev.fit.roster.init) as pool:
            list(pool.map(packet, build.fit.prev.fit.dev.batches()))
    else:
        train()
