"""Learn to withhold uncorroborated template lines only in drawings with unclosed faces."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from shapely.geometry import LineString
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_notched_surfaces as model
from .. import roof_template_evidence as lines
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import notched_surface_features as data
from . import notched_surface_trial as trial
from .aerial_terrace_trial import inputs
from .fit_local_terraces import exported
from .notched_surface_corpus import load_split
from .small_eave_returns import read


@lru_cache(maxsize=2)
def references(part):
    corpus = read(trial.WORK / "training-corpus.json")
    return {
        r["id"]: r["internalLines"]
        for r in load_split(corpus, "train" if part == "fit" else "calibration")
    }


def labels(paths, rows, truth, g):
    gold = [(k, np.asarray(p) * g) for k, p in ((q["kind"], q["points"]) for q in truth)]
    paths = paths * g
    protected = np.zeros(len(paths), bool)
    matched = np.zeros(len(paths), bool)
    for kind in ("ridge", "hip", "valley"):
        indices = [i for i, r in enumerate(rows) if r["kind"] == kind]
        for _, j in line_match_pairs(
            [p.tolist() for k, p in gold if k == kind], [paths[i].tolist() for i in indices]
        ):
            matched[indices[j]] = True
    for i, path in enumerate(paths):
        s = LineString(path)
        direction = (path[-1] - path[0]) / max(s.length, 1e-9)
        for _, p in gold:
            ref = LineString(p)
            if (
                ref.length > 0
                and abs(direction @ ((p[-1] - p[0]) / ref.length)) >= 0.95
                and s.intersection(ref.buffer(0.5, cap_style="flat")).length
                >= min(0.65, 0.25 * min(s.length, ref.length))
            ):
                protected[i] = True
                break
    return matched, protected | matched


def extract(job):
    part, _, r = job
    f = trial.WORK / "lines" / part / (r["id"] + ".npz")
    if f.exists():
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    with np.load(trial.WORK / "features" / part / f.name) as stored:
        if not stored["eligible"]:
            np.savez_compressed(f, ok=False)
            return
    graph = trial.graph_v1(job)
    _, _, roof, g, views = inputs(job)
    main, faces = model.parts(graph, roof, g)
    if not lines.open_layout(graph, faces):
        np.savez_compressed(f, ok=False)
        return
    if faces:
        views = [v.with_outline(main) for v in views]
    paths = np.array([r["points"] for r in graph["lines"]])
    x = lines.typed(lines.descriptors(views, paths, g), graph["lines"])
    matched, protected = labels(paths, graph["lines"], references(part)[r["id"]], g)
    np.savez_compressed(f, ok=True, x=x, match=matched, protected=protected)


def fit():
    blocks = []
    for file in sorted((trial.WORK / "lines/fit").glob("*.npz")):
        with np.load(file) as z:
            if z["ok"]:
                blocks.append((z["x"], z["protected"]))
    x = np.concatenate([q[0] for q in blocks])
    y = np.concatenate([q[1] for q in blocks])
    w = np.concatenate([np.full(len(v), 1 / np.sqrt(len(v))) for _, v in blocks]) * np.where(
        y, 3.5, 1.0
    )
    tree = HistGradientBoostingClassifier(
        max_iter=110,
        max_leaf_nodes=12,
        min_samples_leaf=18,
        learning_rate=0.06,
        l2_regularization=4,
        early_stopping=False,
        random_state=773,
    ).fit(x, y, sample_weight=w / w.mean())
    np.savez_compressed(trial.WORK / "line-head.npz", **exported(tree, "fold"))
    print("fit roofs lines protected", len(blocks), len(y), int(y.sum()), flush=True)


if __name__ == "__main__":
    import os

    with ProcessPoolExecutor(6) as pool:
        list(pool.map(extract, [*data.jobs("fit"), *data.jobs("calibrate")], chunksize=3))
    fit()
    os._exit(0)
