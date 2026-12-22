"""Fit proposal and endpoint heads on training geography, preserving human and fresh test roofs."""

import argparse
import hashlib
import inspect
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shapely

from .. import fold_retrace as base
from .. import valley_check_selection as incumbent
from .. import valley_endpoints as ends
from .. import valley_traces as model
from ..evaluate_valley_review import pixel_references
from ..scene_training import atomic_json
from .train_fold_retrace import save_arrays
from .train_valley_branches import export, matching
from .train_valley_endpoints import labeled_roofs
from .train_valley_review import archive
from .valley_endpoint_cases import batches, source_digest
from .valley_review_confirmation import checksum
from .valley_trace_regions import WORK


def baseline(snap, image, roof, g):
    trace = snap["trace"]
    fitted = ends.refine(trace, image, roof, g)
    old = incumbent.select(
        snap["shortlist"], snap["previousSurvey"], trace, image, roof, g, trace["lines"]
    )
    return fitted, ends.apply_to_checks(old, fitted, g)


def feature_digest():
    return hashlib.sha256(
        "".join(
            inspect.getsource(f)
            for f in (
                model.fragments,
                model.proposals,
                model.alternatives,
                baseline,
                landing_examples,
                record,
            )
        ).encode()
    ).hexdigest()


def landing_examples(photo, roof, g, drawing, points, targets, hits, rng):
    if not len(targets):
        return [], []
    edges = ends.context(photo, roof, g)
    if edges is None:
        return [], []
    features, labels = [], []
    graph = [r["points"] for r in drawing]
    for t, h in zip(targets, hits, strict=True):
        indices = np.flatnonzero(h)
        rng.shuffle(indices)
        measured = list(points[indices[:4]])
        # A shortened training mark adds eave and interior landings beyond high-contrast segments.
        length = np.linalg.norm(t[1] - t[0]) * g
        if length >= 2.2:
            clipped = t.copy()
            clipped[0] += (t[1] - t[0]) * rng.uniform(0.26, min(1.35, length * 0.33)) / length
            clipped[1] += (t[0] - t[1]) * rng.uniform(0.26, min(1.35, length * 0.33)) / length
            measured.append(clipped)
        for line in measured:
            mark = (
                t
                if np.linalg.norm(t - line, axis=1).sum()
                <= np.linalg.norm(t[::-1] - line, axis=1).sum()
                else t[::-1]
            )
            for e in (0, 1):
                opts, x = model.alternatives(edges, line, e, graph)
                if not opts:
                    continue
                pred = np.array([o["points"] for o in opts])
                gap = np.linalg.norm(pred - mark[e], axis=1) * g
                perimeter = shapely.distance(roof.boundary, shapely.Point(mark[e])) * g <= 0.20
                valid = (gap <= 0.35) & (gap + 0.08 < np.linalg.norm(mark[e] - line[e]) * g)
                if perimeter:
                    valid &= shapely.distance(roof.boundary, shapely.points(pred)) * g <= 0.15
                features.append(x)
                labels.append(valid)
    return features, labels


def record(job):
    key, region = job
    path = WORK / (key + "-" + region + "-training.npz")
    stamp = source_digest(*job) + feature_digest() + base.model_identity()["checkpointSha256"]
    if path.is_file():
        with np.load(path, allow_pickle=False) as d:
            if str(d["signature"]) == stamp:
                return
    saved = archive(*job)
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))
    xs, ys, classes, weights, endpoint_x, endpoint_y = [], [], [], [], [], []
    stats = Counter()
    for ident, img, roof, g, refs, world, types in labeled_roofs(job):
        stats["roofs"] += 1
        stats["marked"] += len(refs)
        snap = saved[ident]
        fitted, checks = baseline(snap, img, roof, g)
        drawing = fitted["lines"]
        pts, src, x = model.proposals(img, roof, g, checks, drawing)
        if not len(pts):
            continue
        mask = matching(np.asarray(refs).reshape(-1, 2, 2), world(pts))
        positive = mask.any(axis=0)
        ids = np.flatnonzero(~positive & (src != 0))
        rng.shuffle(ids)
        keep = np.sort(np.r_[np.flatnonzero(positive | (src == 0)), ids[:110]])
        c = types(pts[keep])
        xs.append(x[keep])
        ys.append(positive[keep])
        classes.append(c)
        weights.append(np.where(src[keep] == 0, 1.6, 1.0) / np.sqrt(len(keep)))
        stats["matchedCandidates"] += int(positive[keep].sum())
        if region == "bern" and len(refs):
            ex, ey = landing_examples(
                img, roof, g, drawing, pts, pixel_references(refs, world), mask, rng
            )
            endpoint_x.extend(ex)
            endpoint_y.extend(ey)
    save_arrays(
        path,
        x=np.concatenate(xs),
        y=np.concatenate(ys),
        cls=np.concatenate(classes),
        weights=np.concatenate(weights),
        ex=np.concatenate(endpoint_x) if endpoint_x else np.empty((0, 14), np.float32),
        ey=np.concatenate(endpoint_y) if endpoint_y else np.empty(0, bool),
        signature=np.array(stamp),
        stats=np.array(json.dumps(stats)),
    )
    print(key, dict(stats), flush=True)


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    data = {}
    total = {}
    jobs = batches("train")
    for region, bern in (("Bern", True), ("Christchurch", False)):
        parts = []
        stats = Counter()
        for job in jobs:
            if (job[1] == "bern") != bern:
                continue
            with np.load(WORK / (job[0] + "-" + job[1] + "-training.npz"), allow_pickle=False) as d:
                if (
                    str(d["signature"])
                    != source_digest(*job)
                    + feature_digest()
                    + base.model_identity()["checkpointSha256"]
                ):
                    raise ValueError("Stale training examples")
                parts.append({k: d[k] for k in ("x", "y", "cls", "weights", "ex", "ey")})
                stats.update(json.loads(str(d["stats"])))
        data[region] = {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}
        p = data[region]
        wrong = np.isin(p["cls"], (0, 2)) & ~p["y"]
        total[region] = dict(
            **stats,
            examples=len(p["y"]),
            confirmedNegatives=int(wrong.sum()),
            stepNegatives=int(((p["cls"] == 2) & ~p["y"]).sum()),
            unverified=int((~(wrong | p["y"])).sum()),
            landingOptions=len(p["ey"]),
            correctLandings=int(p["ey"].sum()),
        )
    params = {}
    for head in ("hit", "known", "land"):
        xs, ys, ws = [], [], []
        for p in data.values():
            if head == "land":
                if not len(p["ey"]):
                    continue
                x, y = p["ex"], p["ey"]
                w = np.ones(len(y))
            else:
                known = p["y"] | np.isin(p["cls"], (0, 2))
                use = known if head == "hit" else np.ones(len(known), bool)
                x = p["x"][use]
                y = (p["y"] if head == "hit" else known)[use]
                w = p["weights"][use].copy()
                if head == "hit":
                    w *= np.where((p["cls"][use] == 2) & ~y, 1.5, 1)
            # Balance regions and positives while retaining same-roof, physically contradicted competitors.
            frac = 0.36 if head == "hit" else 0.50
            w *= np.where(y, frac / max(1e-9, w[y].sum()), (1 - frac) / max(1e-9, w[~y].sum()))
            xs.append(x)
            ys.append(y)
            ws.append(w)
        x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
        learner = HistGradientBoostingClassifier(
            max_iter=115,
            max_leaf_nodes=19,
            max_depth=6,
            min_samples_leaf=32,
            learning_rate=0.085,
            l2_regularization=2,
            early_stopping=False,
            random_state=239,
        )
        with threadpool_limits(4):
            learner.fit(x, y, sample_weight=w * (len(w) / w.sum()))
        params.update({head + "_" + k: v for k, v in export(learner).items()})
        print("fit", head, len(y), int(y.sum()), flush=True)
    save_arrays(WORK / "fitted.npz", **params)
    atomic_json(
        WORK / "training.json",
        dict(
            training=total,
            modelInputs=feature_digest(),
            areas=[list(j) for j in jobs],
            baseline=base.model_identity(),
            weightsSha256=checksum(WORK / "fitted.npz"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "fit"))
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if a.stage == "prepare":
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(record, batches("train"), chunksize=1))
    else:
        fit()
