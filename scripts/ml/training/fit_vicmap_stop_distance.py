"""Fit signed endpoint corrections with observed optical traces and physically displaced training tips."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .. import vicmap_ridge_stops as station
from .. import vicmap_stop_distance as model
from . import fit_vicmap_junction_ends as junction_fit
from . import fit_vicmap_ridge_stops as fit
from . import mooroolbark_vicmap_corpus as corpus
from . import rank_vicmap_fold_vectors as first
from . import train_vicmap_fold_field as field
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as prior
from . import vicmap_junction_sources as sources
from .fieldwork_native_fold_check import OUT as FIELD
from .fit_mooroolbark_vicmap import seed
from .fit_vicmap_ridge_stops import OUT

FIRST = lru_cache(maxsize=1)(fit.weights)


def observed(k, r, im, g):
    if not k.startswith("ch-"):
        return [
            (np.array(q["points"]), q["kind"], "native model")
            for q in sources.load(r["id"])["proposals"]
        ]
    result = []
    cached = first.WORK / "vectors/rank" / (r["id"] + ".npz")
    if cached.is_file():
        with np.load(cached, allow_pickle=False) as d:
            # Only the original optical pool, excluding the fit-only augmented label rows.
            n = int(d["count"])
            if str(d["chip"]) != first.chip(k, r):
                raise ValueError("Training proposal attached to another image")
            x, p = d["x"][:n], d["paths"][:n]
        prob, extent = first.scores(x, FIELD / "vector-weights.npz")
        dec = first.vectors.decode(p, prob, extent, g, first.POLICIES["long"])
        result.extend((np.asarray(q["points"]), q["kind"], "survey model") for q in dec)
    result.extend((q, None, "image segment") for q in junction_fit.detector(im, g))
    return result


def packet(job):
    k, r = job
    if k not in ("fit", "earlier", "added-fit", "ch-fit"):
        raise ValueError("Held-out roof in distance fit")
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed("learned-tip-distance/" + r["id"]))
    im, roof, g = field.photo_roof(k, r)
    f = station.StopPhoto(im, roof, g)
    marked = [v for v in field.labels(k, r) if v["kind"] in station.KINDS and len(v["points"]) == 2]
    if not marked:
        return None
    original = np.array([v["points"] for v in marked])
    directions = station.units(original)
    lengths = np.linalg.norm(original[:, 1] - original[:, 0], axis=1) * g
    kinds = np.array([station.KINDS.index(v["kind"]) for v in marked])
    rows = []
    for p, kind, tag in observed(k, r, im, g):
        u = station.units(p[None])[0]
        n = np.linalg.norm(p[1] - p[0]) * g
        if n < 1.9:
            continue
        cross = u[::-1] * [-1, 1]
        projections = (original - p[0]) @ u * g
        side = np.abs((original - p[0]) @ cross * g)
        share = np.minimum(projections.max(1), n) - np.maximum(projections.min(1), 0.0)
        ok = (
            (lengths >= 2.0)
            & (abs(directions @ u) > 0.965)
            & (side.mean(1) < 0.40)
            & (side.max(1) < 0.75)
            & (share / np.maximum(n, lengths) > 0.45)
        )
        if kind is not None:
            ok &= kinds == station.KINDS.index(kind)
        ids = np.flatnonzero(ok)
        if not len(ids):
            continue
        i = ids[np.argmax(share[ids] / np.maximum(n, lengths[ids]) - 0.5 * side.mean(1)[ids])]
        gain = [-projections[i].min(), projections[i].max() - n]
        for j, d in enumerate(gain):
            if -2.9 <= d <= 2.2:
                rows.append((p[::-1] if j == 0 else p, kinds[i], d, tag))
    rng.shuffle(rows)
    rows = rows[:36]
    for p, u, kind, length, tag in fit.axes(k, r, rng, g):
        if tag != "marked":
            continue
        normal = u[::-1] * [-1, 1]
        # Include an already correct tip, shortened line and overrun as distinct outcomes.
        for d in (rng.normal(0.0, 0.18), rng.uniform(-2.6, 2.3), rng.uniform(-2.6, 2.3)):
            if length - d < 1.9:
                continue
            a = rng.normal(0, 0.055)
            direction = u * np.cos(a) + normal * np.sin(a)
            centre = p + normal * rng.normal(0, 0.16) / g
            axis = np.array([centre - direction * length / g, centre - direction * d / g])
            rows.append((axis, kind, d, "perturbed mark"))
    if not rows:
        return None
    paths, types, target, tags = zip(*rows, strict=True)
    x = model.describe(f, paths, types, FIRST())
    weight = [
        {"native model": 10.0, "survey model": 2.5, "image segment": 1.1, "perturbed mark": 1.0}[
            tag
        ]
        * (3.0 if not k.startswith("ch-") else 1.0)
        for tag in tags
    ]
    return r["id"], x, np.asarray(target), np.array(weight), Counter(tags)


def run():
    jobs = sources.groups()["fit"]
    parts = []
    counts = Counter()
    used = []
    with ProcessPoolExecutor(6) as pool:
        for row in pool.map(packet, jobs, chunksize=3):
            if row is not None:
                uid, x, y, w, stats = row
                used.append(uid)
                parts.append((x, y, w))
                counts.update(stats)
    x, y, w = (np.concatenate(v) for v in zip(*parts, strict=True))
    learner = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=115,
        max_depth=4,
        max_leaf_nodes=15,
        min_samples_leaf=22,
        learning_rate=0.07,
        l2_regularization=4.0,
        early_stopping=False,
        random_state=12857,
    )
    with threadpool_limits(limits=3):
        learner.fit(x, y, sample_weight=w)
    pack = prior.export(learner)
    np.testing.assert_allclose(
        prior.endpoint_score(pack, x[::109]), learner.predict(x[::109]), atol=1e-8
    )
    dest = OUT / "distance-weights.npz"
    np.savez_compressed(dest, **pack)
    corpus.save(
        OUT / "distance-training.json",
        dict(
            roofs=sorted(used),
            samples=len(y),
            types=dict(counts),
            nativeRoofs=sum((not k.startswith("ch-")) and r["id"] in used for k, r in jobs),
            weights=old.sha(dest),
            first=old.sha(OUT / "stop-weights.npz"),
            source=old.sha(Path(model.__file__)),
            trainer=old.sha(Path(__file__)),
        ),
    )
    print("Learned signed displacement", len(used), len(y), dict(counts), flush=True)


@lru_cache(maxsize=1)
def weights():
    d = json.loads((OUT / "distance-training.json").read_bytes())
    dest = OUT / "distance-weights.npz"
    if (
        d["weights"] != old.sha(dest)
        or d["source"] != old.sha(Path(model.__file__))
        or d["trainer"] != old.sha(Path(__file__))
        or d["first"] != old.sha(OUT / "stop-weights.npz")
    ):
        raise ValueError("Changed displacement recipe or weights")
    with np.load(dest, allow_pickle=False) as f:
        return dict(f)


if __name__ == "__main__":
    run()
