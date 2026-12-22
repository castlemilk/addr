"""Train on previous development roofs only. Calibrate on graph decisions, one mark per line."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_valley_release as model
from . import evaluate_valley_layouts as layouts
from . import train_valley_choices as choices
from .edit_crest_weights import write_atomic_npz
from .terrace_rim_learning import reference_pairs
from .train_interior_valleys import export
from .train_paired_valley_junctions import initialise_runtime
from .validate_valley_geographies import digest, read, write
from .valley_release_sources import OUT, WORK


def sample(job):
    source, g, p, x = job
    file = Path(source["path"])
    if digest(file) != source["sha256"]:
        raise ValueError("Image changed")
    with Image.open(file) as im:
        return np.column_stack((model.strip(im, g, p), model.neighbourhood(p, x)))


def fit():
    split = "train"
    file = choices.src.WORK / (split + ".npz")
    card = model.parent.registered()[0]["train"]
    zfile = choices.WORK / (split + "-context.npy")
    if (
        card["bank"] != digest(file)
        or card["context"] != digest(zfile)
        or card["source"] != digest(choices.src.OUT / "train-annotations.jsonl.gz")
    ):
        raise ValueError("Training inputs changed")
    with np.load(file) as a:
        p, x, ids, y = [a[k] for k in ("p", "x", "ids", "y")]
    rows = choices.src.rosters()[split]
    starts = np.flatnonzero(np.diff(ids, prepend=-1))
    tasks = [
        (rows[ids[i]]["image"], rows[ids[i]]["metresPerPixel"], p[i:j], x[i:j])
        for i, j in zip(starts, np.r_[starts[1:], len(ids)], strict=True)
    ]
    with ProcessPoolExecutor(5, initializer=initialise_runtime) as pool:
        added = np.concatenate(list(pool.map(sample, tasks, chunksize=6)))
    z = np.load(zfile)
    features = np.column_stack((z, added))
    hit, other, exact = y.T
    if not np.isfinite(features).all():
        raise ValueError("Image features")
    print("Training", features.shape, "roofs", len(tasks), "hits", hit.sum(), flush=True)
    # Balance the rare positive lines without letting dense crops or dozens
    # of variants of a particular seam dominate the fit.
    weights = (
        np.select([exact, hit, other], [5.0, 3.4, 1.5], default=1.0)
        / np.sqrt(1 + 0.2 * z[:, 107])
        / np.maximum(1, (np.bincount(ids)[ids] / 150) ** 0.4)
    )
    fit = HistGradientBoostingClassifier(
        learning_rate=0.115,
        max_iter=168,
        max_leaf_nodes=19,
        max_depth=6,
        l2_regularization=2.1,
        early_stopping=False,
        random_state=814,
    )
    fit.fit(features, hit, sample_weight=weights)
    w = export(fit)
    np.testing.assert_allclose(
        model.probability(features[::59], w), fit.predict_proba(features[::59])[:, 1], atol=1e-6
    )
    dest = WORK / "optical.npz"
    write_atomic_npz(dest, w)
    details = dict(
        roofs=len(tasks),
        candidates=len(p),
        positives=int(hit.sum()),
        exact=int(exact.sum()),
        features=features.shape[1],
        tiles=sorted({r["spatialGroup"] for r in rows}),
        sha256=digest(dest),
        source=card["source"],
        candidatesSha=digest(file),
    )
    write(OUT / "training.json", details)
    print(details, flush=True)


@cache
def head():
    dest = WORK / "optical.npz"
    if digest(dest) != read(OUT / "training.json")["sha256"]:
        raise ValueError("Different weights")
    with np.load(dest) as a:
        return dict(a)


def calibration_one(args):
    uid, source, tile, truth = args
    saved = read(layouts.CAL / (uid + ".json"))
    shape = Polygon(saved["shape"]["ring"], saved["shape"]["holes"])
    g = saved["g"]
    with np.load(layouts.CAL / (uid + ".npz")) as a:
        p, x, v = a["p"], a["x"], a["score"]
    b = model.parent.apply(saved["graph"], shape, g, p, x, v)
    if not model.eligible(b, shape, g):
        return
    photo = Path(source["path"])
    if digest(photo) != source["sha256"]:
        raise ValueError("Photograph changed")
    with Image.open(photo) as im:
        z = model.parent.previous.context(p, x)
        opt = model.probability(model.features(im, g, p, x, z), head())
    rows = model.placements(b, shape, g, p, x, v, opt)
    lines = layouts.judge.metric_lines(model.base.previous(b), g)
    already = layouts.judge.score(dict(valley=truth, hip=[], ridge=[]), lines, True)["matchIndices"]
    labels = reference_pairs([q["line"] for q in rows], truth)
    for q, label in zip(rows, labels, strict=True):
        q["match"] = sorted(set(np.flatnonzero(label).tolist()) - set(already))
    return dict(uid=uid, tile=tile, lines=lines, truth=truth, rows=rows)


def collect():
    data = read(layouts.WORK / "development.json")
    card = model.parent.registered()[0]
    path = choices.src.OUT / "calibration-annotations.jsonl.gz"
    if data["weights"] != card["sha256"] or digest(path) != card["calibration"]["source"]:
        raise ValueError("Development inputs changed")
    with gzip.open(path) as f:
        ann = {r["id"]: r for r in map(json.loads, f)}
    rows = {r["id"]: r for r in choices.src.rosters()["calibration"]}
    tasks = []
    training = read(OUT / "training.json")
    for uid in data["roofs"]:
        r = ann[uid]
        if r["tile"] in training["tiles"] or r["sha"] != rows[uid]["image"]["sha256"]:
            raise ValueError("Repeated tile or changed photograph")
        tasks.append(
            (
                uid,
                rows[uid]["image"],
                r["tile"],
                (np.asarray([t["points"] for t in r["valleys"]]) * r["g"]).tolist(),
            )
        )
    with ProcessPoolExecutor(3, initializer=initialise_runtime) as pool:
        records = []
        for i, r in enumerate(pool.map(calibration_one, tasks, chunksize=5)):
            if r:
                records.append(r)
            if i % 100 == 0:
                print(i, len(records), flush=True)
    write(WORK / "placement.json", dict(weights=training["sha256"], records=records))
    print(
        len(records),
        sum(len(r["rows"]) for r in records),
        sum(len({a for q in r["rows"] for a in q["match"]}) for r in records),
        flush=True,
    )


def calibrate():
    from sklearn.linear_model import LogisticRegression

    path = WORK / "placement.json"
    data = read(path)
    training = read(OUT / "training.json")
    if data["weights"] != training["sha256"]:
        raise ValueError("Stale calibration data")
    records = data["records"]
    items = [(r["tile"], q) for r in records for q in r["rows"]]
    x = np.asarray([model.rank_features(q) for _, q in items])
    y = np.asarray([int(bool(q["match"])) for _, q in items])
    group = np.asarray([tile for tile, q in items])

    def fit_rank(use):
        # Variations of one proposed line often outnumber other positives.
        # Calibrate the threshold by the first decision per roof, not per variant.
        rank = LogisticRegression(C=1.5, max_iter=400).fit(x[use], y[use])
        return dict(rank=rank.coef_[0], intercept=rank.intercept_[0])

    folds = {t: fit_rank(group != t) for t in sorted(set(group))}
    checks = []
    for cut in (0.50, 0.53, 0.55, 0.56, 0.58, 0.60, 0.62, 0.65, 0.70):
        status = []
        for r in records:
            if not r["rows"]:
                continue
            order = model.ranked(r["rows"], folds[r["tile"]], cut)
            if order:
                status.append(bool(order[0][1]["match"]))
        checks.append(dict(cut=cut, hits=sum(status), extra=len(status) - sum(status)))
    print(checks, flush=True)
    cut = max(
        # Maximise net recovered marks. Limit extra first choices to 1 per 100
        # eligible development roofs and prefer recall at equal net improvement.
        (r for r in checks if r["extra"] * 100 <= len(records)),
        key=lambda r: (r["hits"] - r["extra"], r["hits"], r["cut"]),
    )["cut"]
    dest = model.MODEL.with_suffix(".npz")
    write_atomic_npz(dest, {**head(), **fit_rank(slice(None))})
    card = dict(
        version=model.VERSION,
        sha256=digest(dest),
        parent=model.parent.registered()[0]["sha256"],
        train=training,
        placement=dict(
            roofs=len(records),
            usable=sum(bool(r["rows"]) for r in records),
            choices=len(y),
            positive=int(y.sum()),
            tiles=sorted(folds),
            source=digest(path),
            firstChoiceByHeldTile=checks,
        ),
        cut=cut,
    )
    write(model.MODEL.with_suffix(".json"), card)
    print(dest, cut, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    stages = dict(fit=fit, collect=collect, calibrate=calibrate)
    parser.add_argument("stage", choices=stages)
    stages[parser.parse_args().stage]()
