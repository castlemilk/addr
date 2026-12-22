"""Fit the final line selector on buildings the RGB field never saw."""

import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from .. import roof_terrace_field as field
from .. import roof_terrace_rims as model
from . import terrace_rim_learning as learn
from . import terrace_rim_trial as trial
from .flat_square_layouts import mesh_file
from .small_eave_returns import read
from .terrace_step_reference import surveyed_steps


def enroll():
    covered = {r["id"] for r in learn.records("train")}
    manifest = read(trial.BASE_CORPUS)
    covered.update(
        r["id"]
        for split in ("calibration", "test", "regression", "human-evaluation")
        for r in trial.corpus.load_split(manifest, split)
    )
    by_group = defaultdict(list)
    for _, folder, r in trial.previous.prior.learning(trial.previous.prior.TRAIN):
        if r["id"] in covered or r["tile"] in trial.previous.prior.DEV_TILES:
            continue
        a = mesh_file(folder)[r["id"]]
        tri = np.asarray(a["mesh"])
        fam, _ = trial.samples.surface_label(tri)
        count = len(surveyed_steps(tri, a["pixelOrigin"], r["g"]))
        by_group[(r["tile"], fam, bool(count))].append((count, r["id"], str(folder)))
    folders = defaultdict(set)
    for (_, fam, steps), rows in sorted(by_group.items()):
        n = 24 if steps and fam in ("mixed", "low") else 15 if fam == "low" else 8
        # Draw from different complexity levels, including ordinary one-step buildings.
        ordered = sorted(rows)
        for j in np.linspace(0, len(ordered) - 1, min(n, len(ordered)), dtype=int):
            _, uid, name = ordered[j]
            folders[name].add(uid)
    records = [
        trial.corpus.swiss(("terrace selector extension", Path(name), r), "train")
        for name, ids in folders.items()
        for r in read(Path(name) / "inputs.json")
        if r["id"] in ids
    ]
    records.sort(key=lambda r: r["id"])
    (trial.WORK / "selector-training.jsonl").write_bytes(
        b"".join(trial.corpus.encoded(r) for r in records)
    )
    print("selector training", len(records), flush=True)


@cache
def network():
    cv2.setNumThreads(1)
    return cv2.dnn.readNetFromONNX(str(trial.WORK / "terrace-field.onnx"))


def extract(job):
    part, r = job
    dest = trial.WORK / "field-candidates" / part / (r["id"] + ".npz")
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    roof, g, im, optics, views = learn.photographed(r)
    form = model.family_scores(views)
    ref = (
        np.array([q["points"] for q in r["internalLines"] if q["kind"] == "terrace-step"]).reshape(
            -1, 2, 2
        )
        * g
    )
    meta = dict(
        ref=ref,
        g=g,
        family=r["roofFamily"],
        tile=r["spatialGroup"],
        plane=r["singlePlane"],
        form=form,
    )
    if not learn.broad(form):
        np.savez_compressed(dest, ok=False, **meta)
        return
    if part == "focus":
        graph = read(trial.previous.WORK / "frozen-drawings/edited" / (r["id"] + ".json"))
    else:
        graph = learn.baseline(r, im, optics, roof, g)
    if not model.eligible(graph):
        np.savez_compressed(dest, ok=False, **meta)
        return
    p, x, width = field.proposals(network(), views, roof, g, form)
    if not len(p):
        np.savez_compressed(dest, ok=False, **meta)
        return
    existing = np.array([v["points"] for v in graph.get("terraceSteps", [])]).reshape(-1, 2, 2) * g
    occupied = np.array([v["points"] for v in graph.get("lines", [])]).reshape(-1, 2, 2) * g
    np.savez_compressed(
        dest,
        ok=True,
        p=p * g,
        x=x,
        nativeWidth=width,
        y=learn.reference_pairs(p * g, ref).any(1),
        existing=existing,
        occupied=occupied,
        **meta,
    )


def collect():
    for part in ("focus", "train", "calibration"):
        if part == "train":
            with (trial.WORK / "selector-training.jsonl").open() as f:
                rows = list(map(json.loads, f))
        else:
            rows = list(learn.records(part))
        with ProcessPoolExecutor(6) as pool:
            for i, _ in enumerate(pool.map(extract, [(part, r) for r in rows], chunksize=3), 1):
                if i % 450 == 0:
                    print(part, i, flush=True)
        print("complete", part, len(rows), flush=True)


def dataset(part):
    rows = []
    for f in sorted((trial.WORK / "field-candidates" / part).glob("*.npz")):
        with np.load(f, allow_pickle=False) as r:
            if r["ok"]:
                rows.append(dict(r, id=f.stem))
    return rows


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .fit_local_terraces import exported

    rows = dataset("train")
    x = np.vstack([r["x"] for r in rows])
    y = np.concatenate([r["y"] for r in rows])
    w = np.concatenate([np.full(len(r["x"]), 1 / np.sqrt(len(r["x"]))) for r in rows])
    w /= w.mean()
    clf = HistGradientBoostingClassifier(
        max_iter=150,
        max_leaf_nodes=14,
        min_samples_leaf=23,
        learning_rate=0.065,
        l2_regularization=5,
        early_stopping=False,
        random_state=350,
    ).fit(x, y, sample_weight=w * np.where(y, 3.0, 1.0))
    np.savez_compressed(trial.WORK / "selector.npz", **exported(clf, "selector"))
    print("selector fit", len(rows), len(y), int(y.sum()), x.shape[1], flush=True)


if __name__ == "__main__":
    import sys

    {"enroll": enroll, "collect": collect, "fit": fit}[sys.argv[1]]()
    os._exit(0)
