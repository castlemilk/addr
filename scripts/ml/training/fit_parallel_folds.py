"""Fit a directional duplicate decision on measured folds, nearby real folds and offset copies."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.geometry import LineString

from .. import roof_parallel_folds as model
from ..scene_training import atomic_json
from .edit_crest_weights import proximity, write_atomic_npz
from .evaluate_valley_network import layers
from .fit_valley_network import WORK as DEV
from .fit_valley_network import case_keys
from .measure_line_continuity import CLASSES
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import WORK, areas, records
from .train_valley_branches import export


def reference_layer(refs, rng=None):
    rows = []
    for kind in model.KINDS:
        for i, points in enumerate(refs[kind]):
            rows.append(
                dict(
                    id=f"{kind}-{i}",
                    kind=kind,
                    points=points,
                    source={
                        "ridge": "learnedWingRidge",
                        "valley": "roofValleyRecovery",
                        "hip": "directRoofCrests",
                    }[kind],
                    score=float(rng.uniform(0.50, 0.98)) if rng is not None else 0.95,
                )
            )
    return {"lines": rows, "apexes": []}


def labels(pair, layer, refs, g, classify):
    rows = [layer["lines"][i] for i in pair.indices]
    p = np.asarray([r["points"] for r in rows])
    near = np.array([proximity(p, refs[k], g) for k in model.KINDS])
    code = np.array([CLASSES[r["kind"]] for r in rows])
    measured = np.full(2, -1, int) if classify is None else classify(p)
    fits = np.array([near[model.KINDS.index(r["kind"]), i] for i, r in enumerate(rows)]) | (
        measured == code
    )
    physical = near.any(0) | (measured > 0)
    known_absent = ~physical & ((classify is None) | (measured == 0))
    # Both rays may describe valid structures, even when the predicted fold types disagree.
    return [
        0 if physical[b] else 1 if fits[a] and known_absent[b] else -1 for a, b in ((0, 1), (1, 0))
    ]


def controls(frame, refs, rng=None):
    layer = reference_layer(refs, rng)
    outcomes = []
    neighbours = []
    for i, j, band in model.bands(layer, frame.g):
        if np.abs((band[0] - band[1]) @ band[2]).mean() * frame.g < 0.55:
            continue
        neighbours.append((i, j))
        pair = model.evidence(frame, layer, i, j, band)
        if pair is not None:
            outcomes.append(pair)
    return layer, outcomes, neighbours


def fragment(p, direction, normal, length, g, offset, rng):
    # Independent endpoints prevent the learner using line length as the answer.
    t = np.array([rng.uniform(0, 0.19), rng.uniform(0.77, 1.0)])[:, None]
    return p[0] + t * length * direction + (offset + rng.uniform(-0.06, 0.06, (2, 1))) * normal / g


def shifted(frame, refs, rng):
    for kind in model.KINDS:
        for index in rng.permutation(len(refs[kind]))[:2]:
            p = np.asarray(refs[kind][index])
            u, length = model.continuity.unit(p)
            if length * frame.g < 1.6:
                continue
            n = model.continuity.perpendicular(u)

            a = fragment(p, u, n, length, frame.g, rng.uniform(-0.09, 0.09), rng)
            b = fragment(
                p, u, n, length, frame.g, rng.choice((-1, 1)) * rng.uniform(0.42, 1.43), rng
            )
            if not all(frame.safe.covers(LineString(q)) for q in (a, b)):
                continue
            other = (
                kind if rng.random() < 0.62 else rng.choice([k for k in model.KINDS if k != kind])
            )
            layer = dict(
                lines=[
                    dict(
                        id=str(i),
                        kind=str(k),
                        points=q.tolist(),
                        score=float(rng.uniform(0.5, 0.98)),
                        source="directRoofCrests",
                    )
                    for i, (q, k) in enumerate(((a, kind), (b, other)))
                ],
                apexes=[],
            )
            for pair in model.inspect(layer, frame):
                yield layer, pair


def collect(job):
    cv2.setNumThreads(1)
    x, y, origin, ids = [], [], [], []
    unknown = 0
    for uid, photo, roof, g, refs, clf, old in records("train", job):
        ids.append(case_keys(job, [uid])[0])
        frame = model.Aerial(photo, roof, g)
        rng = np.random.default_rng(
            int.from_bytes(hashlib.sha256(("/".join(job) + uid).encode()).digest()[:8], "big")
        )
        seen = set()

        def add(pair, values, origin_id, seen=seen):
            nonlocal unknown
            for obs, value in zip(pair.features, values, strict=True):
                key = obs.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                if value < 0:
                    unknown += 1
                else:
                    x.append(obs)
                    y.append(value)
                    origin.append(origin_id)

        for layer in layers(old).values():
            for pair in model.inspect(layer, frame):
                add(pair, labels(pair, layer, refs, g, clf), 0)
        if clf is None:
            _, pairs, _ = controls(frame, refs, rng)
            for pair in pairs:
                add(pair, [0, 0], 1)
        for layer, pair in shifted(frame, refs, rng):
            add(pair, labels(pair, layer, refs, g, clf), 2)
    target = WORK / "features" / ("-".join(job) + ".npz")
    target.parent.mkdir(exist_ok=True, parents=True)
    write_atomic_npz(
        target,
        dict(
            x=np.asarray(x, dtype="f").reshape(-1, len(model.FEATURES)),
            y=np.array(y),
            origin=np.array(origin),
            ids=json.dumps(ids),
            unknown=unknown,
            source=digest(model.__file__),
        ),
    )
    print("pair observations", job[0], len(x), flush=True)
    return target


def fit(workers):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    with ProcessPoolExecutor(workers) as pool:
        paths = list(pool.map(collect, areas("train")))
    xx, yy, origins, ids, unknown = [], [], [], [], 0
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            if str(z["source"]) != digest(model.__file__):
                raise ValueError("Pair features changed during fitting")
            xx.append(z["x"])
            yy.append(z["y"])
            origins.append(z["origin"])
            ids.extend(json.loads(str(z["ids"])))
            unknown += int(z["unknown"])
    if len(set(map(tuple, ids))) != len(ids) or sorted(ids) != sorted(
        json.loads((DEV / "dev-ids.json").read_bytes())["train"]
    ):
        raise ValueError("Training roofs do not match the frozen geographical split")
    x, y, orig = np.concatenate(xx), np.concatenate(yy), np.concatenate(origins)
    clf = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=15,
        max_depth=5,
        min_samples_leaf=24,
        l2_regularization=4.0,
        learning_rate=0.07,
        early_stopping=False,
        random_state=1515,
    )
    # Actual detector pairs have the same provenance and confidence distribution as delivery.
    # Give extra weight to known two-fold negatives. An incorrect deletion cannot be recovered downstream.
    with threadpool_limits(limits=3):
        clf.fit(x, y, sample_weight=np.choose(orig, [3.0, 6.0, 1.0]))
        params = export(clf)
        sample = x[:: max(1, len(x) // 600)]
        if not np.allclose(
            model.valley_branches.probabilities(sample, params),
            clf.predict_proba(sample)[:, 1],
            atol=1e-8,
        ):
            raise ValueError("Portable pair weights differ from the fitted model")
    weights = WORK / "weights.npz"
    write_atomic_npz(weights, params)
    totals = {
        name: dict(
            keep=int(((orig == i) & (y == 0)).sum()), withdraw=int(((orig == i) & (y == 1)).sum())
        )
        for i, name in enumerate(("actual", "surveyedNeighbours", "offsetCandidates"))
    }
    atomic_json(
        WORK / "fit.json",
        dict(
            roofs=len(ids),
            ids=sorted(ids),
            observations=len(y),
            unknown=unknown,
            examples=totals,
            weights=digest(weights),
            model=digest(model.__file__),
        ),
    )
    print("Fitted", len(ids), totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    fit(parser.parse_args().workers)
