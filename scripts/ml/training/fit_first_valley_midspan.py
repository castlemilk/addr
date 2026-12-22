"""Fit the crest-pair channel head on separate real roofs, and cache its inference on bare aerials."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from sklearn.ensemble import ExtraTreesRegressor

from .. import first_valley_junctions as model
from .. import parallel_roof_bays, valleys_between_crests
from . import first_valley_sources as data
from .first_valley_replay import evaluation
from .fit_roof_shapes import arrays
from .terrace_rim_learning import reference_pairs
from .train_paired_valley_junctions import initialise_runtime
from .train_wing_valley_spans import endpoint_gaps, survey_lines
from .validate_valley_geographies import digest, read, write


def prepare(task):
    split, r = task
    g = r["metresPerPixel"]
    uid = r["id"]
    roof = Polygon(r["eave"]["ring"], r["eave"]["holes"])
    if split != "train":
        graph = read(data.WORK / "graphs" / split / (uid + ".json")).get("graph")
        if not graph or not model.eligible(graph, roof, g):
            return
        roof = model.active(roof, graph)
    photo = Image.open(r["image"]["path"]).convert("RGB")
    if split == "train":
        bay, features = parallel_roof_bays.observe(photo, roof, g)
    else:
        with np.load(data.WORK / "bank" / split / (uid + ".npz")) as d:
            bay, features = d["bay"], d["bf"]
    p, x = valleys_between_crests.observe(photo, roof, g, bay, features)
    saved = dict(mids=p, mx=x)
    if split == "train":
        truth = survey_lines(r, "valley")
        matches = reference_pairs(p, truth)
        gaps = endpoint_gaps(p, truth)
        precise = (
            np.where(matches, np.exp(-0.5 * (gaps / 0.75) ** 2), 0).max(1)
            if len(truth)
            else np.zeros(len(p))
        )
        saved["y"] = np.column_stack((matches.any(1), precise))
    folder = data.WORK / "midspan" / split
    folder.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(folder / (uid + ".npz"), **saved)


def run(split):
    roofs = [r for r, _ in evaluation()] if split == "test" else data.population(split)
    with ProcessPoolExecutor(6, initializer=initialise_runtime) as pool:
        list(pool.map(prepare, ((split, r) for r in roofs)))
    if split != "train":
        return
    X = []
    Y = []
    W = []
    for r in roofs:
        with np.load(data.WORK / "midspan/train" / (r["id"] + ".npz")) as d:
            x, y = d["mx"], d["y"]
            if not len(y):
                continue
            w = np.where(y[:, 0] > 0, min(16.0, 32 / max(1, y[:, 0].sum())), 1)
            X.append(x)
            Y.append(y)
            W.append(w)
    X = np.concatenate(X)
    Y = np.concatenate(Y)
    regr = ExtraTreesRegressor(
        n_estimators=112,
        min_samples_leaf=3,
        max_depth=18,
        max_features=0.7,
        bootstrap=True,
        random_state=36120,
        n_jobs=6,
    )
    regr.fit(X, Y, sample_weight=np.concatenate(W))
    file = data.WORK / "midspan.npz"
    np.savez_compressed(file, **arrays(regr))
    report = read(data.WORK / "fit.json")
    report.update(
        midspanWeights=digest(file),
        midspanTrainingExamples=len(X),
        midspanPositiveExamples=int(Y[:, 0].sum()),
    )
    write(data.WORK / "fit.json", report)
    print(len(X), int(Y[:, 0].sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("train", "calibration", "test"))
    run(p.parse_args().split)
