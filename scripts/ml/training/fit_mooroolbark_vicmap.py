"""Fit local edge evidence, transfer surveyed fold types and calibrate on separate geography."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.geometry import Polygon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .. import vicmap_fold_support as model
from . import mooroolbark_vicmap_corpus as corpus
from .mooroolbark_vicmap_trial import image, survey_image


def seed(uid):
    return int(corpus.digest(uid.encode())[:8], 16)


def head(x, y, weight):
    scale = StandardScaler().fit(x, sample_weight=weight)
    fit = LogisticRegression(C=0.45, max_iter=300, random_state=701).fit(
        scale.transform(x), y, sample_weight=weight
    )
    return dict(
        mean=scale.mean_.tolist(),
        scale=scale.scale_.tolist(),
        coef=fit.coef_.tolist(),
        bias=fit.intercept_.tolist(),
        classes=fit.classes_.tolist(),
    )


def shifted(paths, offset):
    v = paths[:, 1] - paths[:, 0]
    n = v[:, ::-1] * [-1, 1] / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
    return paths + n[:, None] * offset


def agreed(proposed, reference, g, distance=0.45):
    """Metric support on both finite segments, rejecting a tiny overlap with a long crest."""
    if not len(reference):
        return np.zeros(0, bool)
    v = proposed[1] - proposed[0]
    line_length = np.linalg.norm(v)
    u = v / max(line_length, 1e-7)
    d = reference - proposed[0]
    along = d @ u
    cross = np.abs(d @ (u[::-1] * [-1, 1]))
    vec = reference[:, 1] - reference[:, 0]
    ln = np.linalg.norm(vec, axis=1)
    overlap = np.minimum(along.max(axis=1), line_length) - np.maximum(along.min(axis=1), 0)
    return (
        (np.abs(vec @ u) > 0.96 * ln)
        & (cross.mean(axis=1) * g < distance)
        & (overlap >= 0.54 * np.maximum(line_length, ln))
    )


def stable_edges(view):
    """Repeatable lines inside a proposed dwelling are weak optical labels only."""
    blur = cv2.GaussianBlur(view.gray, (0, 0), max(0.75, 0.18 / view.g))
    det = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(blur)[0]
    if det is None:
        return np.empty((0, 2, 2))
    second = det.reshape(-1, 2, 2)
    accepted = []
    order = np.argsort(-np.linalg.norm(view.segments[:, 1] - view.segments[:, 0], axis=1))
    for line in view.segments[order]:
        if np.linalg.norm(line[1] - line[0]) * view.g < 2.1:
            break
        if agreed(line, second, view.g, 0.22).any():
            accepted.append(line / view.scale + view.origin)
        if len(accepted) == 12:
            break
    return np.asarray(accepted).reshape(-1, 2, 2)


def eave_examples(row):
    if not row["rings"]:
        return None
    cv2.setNumThreads(1)
    g = row["g"]
    shape = Polygon(row["rings"][0], row["rings"][1:])
    if not shape.is_valid or not 18 < shape.area * g * g < 2400:
        return None
    view = model.reader(image(row), shape, g)
    human = row["scope"] == "human-eave"
    if human:
        r = np.asarray(shape.simplify(0.10 / g).exterior.coords)
        pos = np.stack([r[:-1], r[1:]], axis=1)
        pos = pos[np.linalg.norm(pos[:, 1] - pos[:, 0], axis=1) * g >= 1.5]
    else:
        pos = stable_edges(view)
    if not len(pos):
        return None
    paths = np.concatenate([pos, shifted(pos, 0.85 / g), shifted(pos, -0.85 / g)])
    f = model.optical(view, paths)[:, 2:]
    y = np.repeat([1, 0, 0], len(pos))
    # Equal total mass per roof, and a lower contribution from unlabelled imagery.
    return f, y, np.where(y, 2.0, 1.0) * (1.0 if human else 0.35) / len(pos), row["id"]


def pack(examples):
    x, y, w, ids = zip(*(e for e in examples if e is not None), strict=True)
    return np.concatenate(x), np.concatenate(y), np.concatenate(w), list(ids)


def swiss_examples(job):
    row, edge = job
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed(row["id"]))
    g = row["metresPerPixel"]
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    if not roof.is_valid or roof.area * g * g < 25:
        return None
    view = model.reader(survey_image(row), roof, g)
    corners = model.Corners(roof, g)
    marks = [
        r
        for r in row["internalLines"]
        if r["kind"] in model.KINDS
        and np.linalg.norm(np.subtract(r["points"][-1], r["points"][0])) * g >= 1.25
    ]
    true = np.asarray([[r["points"][0], r["points"][-1]] for r in marks], float).reshape(-1, 2, 2)
    kinds = np.array([r["kind"] for r in marks])
    folds = list(true)
    labels = list(kinds)
    pools = []
    if len(true):
        interior = model.nodes(true, roof, g)
        if len(interior):
            # Real junctions and modest location error simulate an automatic drawing.
            for jitter in (0.0, 0.38):
                candidates = model.branches(
                    corners, interior + rng.normal(0, jitter / g, interior.shape)
                )
                pools.extend(p for p, _ in candidates)
        offset = rng.uniform(0.8, 1.5, (len(true), 1, 1)) * rng.choice([-1, 1], (len(true), 1, 1))
        pools.extend(shifted(true, offset / g))
    # Flat survey roofs, panels and unmarked strong seams supply hard negatives.
    native = view.segments / view.scale + view.origin
    if len(native):
        pools.extend(native[rng.permutation(len(native))[:12]])
    for i in rng.permutation(len(pools))[:60]:
        path = pools[i]
        match = np.flatnonzero(agreed(path, true, g))
        folds.append(path)
        labels.append(str(kinds[match[0]]) if len(match) else "none")
    if not folds:
        return None
    indices = rng.permutation(len(folds))[:95]
    feats = model.fold_features(view, corners, np.array(folds)[indices], edge)
    return feats, np.array(labels)[indices], np.full(len(indices), 20 / len(indices)), row["id"]


def choose_threshold(probabilities, labels, target, min_precision, floor):
    possible = []
    for threshold in np.arange(floor, 0.981, 0.025):
        take = probabilities >= threshold
        hits = int((take & (labels == target)).sum())
        if hits >= 4 and hits / max(1, int(take.sum())) >= min_precision:
            possible.append((hits, float(threshold)))
    return round(max(possible, key=lambda q: (q[0], -q[1]))[1], 4) if possible else 0.99


def fit():
    local = corpus.records(corpus.REPORT / "corpus.jsonl")
    included = [r for r in local if r["split"] in ("train", "validation")]
    with ProcessPoolExecutor(6) as pool:
        out = list(pool.map(eave_examples, included, chunksize=4))
    sets = {}
    for role in ("train", "validation"):
        sets[role] = pack(o for r, o in zip(included, out, strict=True) if r["split"] == role)
    x, y, w, local_ids = sets["train"]
    edge = head(x, y, w)
    vx, vy, vw, local_val = sets["validation"]
    val_scores = model.probability(edge, vx)[:, 1]
    validation = dict(edgeAUC=round(roc_auc_score(vy, val_scores, sample_weight=vw), 4))
    # Threshold for new lines is set on held-out human eaves; weak repeatability labels are excluded here.
    eaves = pack(
        o
        for r, o in zip(included, out, strict=True)
        if r["split"] == "validation" and r["scope"] == "human-eave"
    )
    ex, ey, ew, _ = eaves
    eprob = model.probability(edge, ex)[:, 1]
    validation["humanEaveAUC"] = round(roc_auc_score(ey, eprob, sample_weight=ew), 4)
    edge_cut = float(np.clip(np.quantile(eprob[ey == 1], 0.25), 0.42, 0.70))
    swiss_fit = sorted(corpus.records(corpus.SURVEY / "train.jsonl"), key=lambda r: seed(r["id"]))[
        :520
    ]
    tiles = {r["spatialGroup"] for r in swiss_fit}
    ids = {r["id"] for r in swiss_fit}
    swiss_check = [
        r
        for r in corpus.records(corpus.SURVEY / "calibration.jsonl")
        if r["spatialGroup"] not in tiles and r["id"] not in ids
    ]
    swiss_check = sorted(swiss_check, key=lambda r: seed(r["id"]))[:140]
    if not swiss_check:
        raise ValueError("No independent Swiss calibration geography")
    with ProcessPoolExecutor(6) as pool:
        sfit = pack(pool.map(swiss_examples, [(r, edge) for r in swiss_fit], chunksize=6))
        sval = pack(pool.map(swiss_examples, [(r, edge) for r in swiss_check], chunksize=6))
    sx, sy, sw, sids = sfit
    fold = head(sx, sy, sw)
    fx, fy, _, vids = sval
    fp = model.probability(fold, fx)
    idx = {k: i for i, k in enumerate(fold["classes"])}
    cuts = {k: choose_threshold(fp[:, idx[k]], fy, k, 0.82, 0.50) for k in ("hip", "valley")}
    validation["swissTypedExamples"] = dict(Counter(fy.tolist()))
    card = dict(
        version=model.VERSION,
        edge=edge,
        fold=fold,
        edgeThreshold=round(edge_cut, 4),
        addThreshold=cuts,
        retypeThreshold=0.70,
        train=dict(
            localExamples=len(y), localRoofs=local_ids, swissExamples=len(sy), swissRoofs=sids
        ),
        validation=dict(localRoofs=local_val, swissRoofs=vids, **validation),
        corpusSha256=corpus.digest((corpus.REPORT / "corpus.jsonl").read_bytes()),
    )
    corpus.save(corpus.REPORT / "fit.json", card)
    print(
        dict(
            local=len(local_ids),
            localValidation=len(local_val),
            swiss=len(sids),
            swissValidation=len(vids),
            thresholds=cuts,
            validation=validation,
        ),
        flush=True,
    )


if __name__ == "__main__":
    fit()
