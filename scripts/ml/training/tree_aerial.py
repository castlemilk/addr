"""Fit fixed image and geometry controls using only Vicmap data for supervision."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ..vicmap_archive import ARCHIVE
from . import tree_aerial_features as photo
from . import tree_ensemble
from . import tree_height_data as data
from .tree_heights import metrics, prior

VERSION = "vicmap-tree-aerial-v1"
NORTH = (118441, 80402, 118449, 80408)
BASIC = ["radius", "neighbours", "neighbour_rms"]
OPTIONS = dict(
    loss="absolute_error",
    learning_rate=0.08,
    max_iter=100,
    max_depth=4,
    max_leaf_nodes=12,
    min_samples_leaf=45,
    l2_regularization=1.5,
    early_stopping=False,
    random_state=29790,
)


def north(cell):
    zoom, x, y = cell.split(":")
    left, top, right, bottom = NORTH
    return zoom == "z17" and left <= int(x) < right and top <= int(y) < bottom


def vector(inputs, image):
    r = inputs["radius"]
    count = inputs["neighbours"]
    return np.concatenate(
        ([r, count, math.sqrt(inputs["sum_r2"] / max(1, count))], photo.describe(image, r))
    )


def inputs(source, directory, manifest, archive, split):
    if split not in ("train", "validation"):
        raise ValueError("Forbidden fitting split")
    rows = data.part(directory, manifest, split)
    selected, examples = [], []
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for i, r in enumerate(rows):
            if north(r["cell"]) or not 1 <= r["radius"] <= 12:
                continue
            lon, lat = db.execute("SELECT lon,lat FROM tree WHERE ufi=?", (r["ufi"],)).fetchone()
            image = archive.window(lon, lat)
            if image is None:
                continue
            selected.append(r)
            examples.append(vector(r, image))
            if len(selected) % 1000 == 0:
                print(
                    split,
                    len(selected),
                    "complete windows so far",
                    i + 1,
                    "survey rows",
                    flush=True,
                )
    if len(selected) < (2000 if split == "train" else 100):
        raise ValueError(f"Insufficient aerial {split} coverage")
    return selected, np.stack(examples), np.array([r["height"] for r in selected])


def infer(pack, x):
    return np.round((prior(x[:, 0]) + tree_ensemble.predict(pack, x)).clip(2, 24), 1)


def fit(directory, source, root, archive_path):
    manifest = json.loads((directory / "corpus.json").read_bytes())
    report = json.loads((directory / "report.json").read_bytes())
    if (
        data.sha(directory / "corpus.json") != report["corpusSha256"]
        or data.sha(source) != manifest["sourceSha256"]
    ):
        raise ValueError("Stale tree corpus or source")
    cv2.setNumThreads(1)
    archive = photo.Archive(archive_path)
    train, x, y = inputs(source, directory, manifest, archive, "train")
    validation, a, b = inputs(source, directory, manifest, archive, "validation")
    if data.sha(source) != manifest["sourceSha256"]:
        raise ValueError("Source changed during extraction")
    results = {
        "version": VERSION,
        "heightVerified": False,
        "source": {**data.META, "attribution": manifest["provenance"]["attribution"]},
        "imagery": archive.source,
        "sourceSha256": manifest["sourceSha256"],
        "corpusSha256": report["corpusSha256"],
        "north": NORTH,
        "options": OPTIONS,
        "sklearn": sklearn.__version__,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "features": BASIC + photo.FEATURES,
        "columns": {"geometry": len(BASIC), "aerial": x.shape[1]},
        "radiusRange": [float(x[:, 0].min()), float(x[:, 0].max())],
        "inputs": {},
        "weights": {},
        "validation": {"prior": metrics(prior(a[:, 0]), b)},
        "code": {
            p.name: data.sha(p)
            for p in (
                Path(__file__),
                Path(photo.__file__),
                Path(tree_ensemble.__file__),
                Path(__file__).with_name("tree_heights.py"),
            )
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp, threadpool_limits(limits=1):
        dest = Path(tmp)
        (dest / "tiles.json").write_bytes(data.encode(archive.used))
        results["tilesSha256"] = data.sha(dest / "tiles.json")
        for key, rows, values in (("train", train, x), ("validation", validation, a)):
            path = dest / f"{key}.jsonl"
            with path.open("xb") as output:
                output.writelines(
                    data.encode({"ufi": r["ufi"], "cell": r["cell"], "features": v.tolist()})
                    for r, v in zip(rows, values, strict=True)
                )
            results["inputs"][key] = {
                "n": len(rows),
                "cells": len({r["cell"] for r in rows}),
                "sha256": data.sha(path),
            }
        residual = y - prior(x[:, 0])
        for key, n in results["columns"].items():
            learner = HistGradientBoostingRegressor(**OPTIONS).fit(x[:, :n], residual)
            weights = tree_ensemble.export(learner)
            path = dest / f"{key}.npz"
            np.savez_compressed(path, **weights)
            results["weights"][key] = data.sha(path)
            # Test exported numeric arrays, never unpickle an estimator.
            with np.load(path, allow_pickle=False) as handle:
                pack = dict(handle)
            np.testing.assert_allclose(
                tree_ensemble.predict(pack, x[:, :n]), learner.predict(x[:, :n]), atol=1e-8
            )
            results["validation"][key] = metrics(infer(pack, a[:, :n]), b)
        (dest / "report.json").write_bytes(data.encode(results))
        finished = data.publish(dest, root)
    print("Inputs", results["inputs"])
    print("Validation", results["validation"])
    print("Frozen", finished)
    return finished


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--source", type=Path, default=data.SOURCE)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    fit(args.run, args.source, args.run / "aerial", args.archive)
