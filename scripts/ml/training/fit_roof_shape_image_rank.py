"""Fit the image-map line selector on roofs excluded from fitting the neural image model."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_shape_image as image_model
from .. import roof_shape_model as model
from ..scene_training import atomic_json
from . import fit_roof_shapes as build
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays

OUT, WORK = build.OUT, build.WORK


def packet(job):
    a, t, i, _ = job
    training = json.loads((OUT / "image-training.json").read_bytes())
    used = set(training["imageIds"] + training["epochSelectionIds"])
    if model.DIGEST(image_model.IMAGE) != training["onnx"]:
        raise ValueError("Image weights differ")
    originals = {r["id"]: r for r in saved(build.fit.prev.fit.dev.path(job))["rows"]}
    tile = build.fit.prev.fit.roster.tile_surface(t)
    rows = []
    for r in saved(build.source(job)):
        if r["id"] in used or "aerial" not in r:
            continue
        roof, g, _, _, ref = build.fit.context(originals[r["id"]], tile)
        with Image.open(build.fit.prev.fit.dev.WORK / "training-photos" / (r["id"] + ".png")) as im:
            base = model.previous.revise(im, roof, g, r["aerial"])
            _, raw = model.inputs(im, roof, g, base)
            options = image_model.feature_options(im, roof, g, base, raw, training["onnx"])
        before = build.dev.metrics(base, ref, g)
        choices = [
            [name, x.tolist(), (build.dev.metrics(graph, ref, g) - before).tolist()]
            for name, graph, x in options
        ]
        rows.append(dict(id=r["id"], split=r["split"], aerial=dict(options=choices)))
    compressed(WORK / "image-rank" / f"{a}-{t}-{i}.json.gz", rows)


def train():
    rows = [
        r
        for j in build.fit.prev.fit.dev.batches()
        for r in saved(WORK / "image-rank" / f"{j[0]}-{j[1]}-{j[2]}.json.gz")
    ]
    tr = [r for r in rows if r["split"] == "train"]
    cal = [r for r in rows if r["split"] == "calibration"]
    ids = {r["id"] for r in rows}
    learnt = json.loads((OUT / "image-training.json").read_bytes())
    whole = json.loads((OUT / "training.json").read_bytes())
    if len(ids) != len(rows) or ids.intersection(learnt["imageIds"] + learnt["epochSelectionIds"]):
        raise ValueError("Image training or validation roof reused in ranker")
    if {r["id"] for r in cal} != set(whole["calibrationIds"]):
        raise ValueError("Image calibration differs from the locked roster")
    cases = [r["aerial"]["options"] for r in tr if r["aerial"]["options"]]
    x = np.array([x for opts in cases for _, x, _ in opts])
    y = np.array([d for opts in cases for _, _, d in opts])
    weight = [1 / np.sqrt(len(opts)) for opts in cases for _ in opts]
    forest = ExtraTreesRegressor(
        n_estimators=100,
        min_samples_leaf=4,
        max_depth=11,
        max_features=0.82,
        random_state=4734,
        n_jobs=2,
    )
    scale = np.array([1.0, 1.0, 0.18, 0.75])
    forest.fit(x, y * scale, sample_weight=weight)
    head = build.arrays(forest)
    head["values"] /= scale
    np.testing.assert_allclose(
        model.estimates(x[::17], head), forest.predict(x[::17]) / scale, atol=1e-8
    )
    save_arrays(image_model.RANK, **head)
    categories = [
        k + "-" + state
        for k in ("single-plane", "ridge", "hip", "valley")
        for state in ("blank", "drawn")
    ]
    rules, gains = build.validation(cal, "aerial", head, categories)
    atomic_json(
        OUT / "image-selection.json",
        dict(
            policy=rules,
            calibration=gains,
            trainingIds=sorted(r["id"] for r in tr),
            trainingProposals=len(y),
            calibrationIds=sorted(r["id"] for r in cal),
            imageWeights=model.DIGEST(image_model.IMAGE),
            featureCode=model.DIGEST(image_model.__file__),
        ),
    )
    print("Aerial selectors", rules, gains, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("data", "fit"))
    if p.parse_args().stage == "data":
        with ProcessPoolExecutor(5, initializer=build.fit.prev.fit.roster.init) as pool:
            list(pool.map(packet, build.fit.prev.fit.dev.batches()))
    else:
        train()
