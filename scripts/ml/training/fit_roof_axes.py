"""Learn when a single observed or refitted axis preserves the measured folds on a roof."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.geometry import LineString

from .. import roof_pair_axes as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from . import reserve_roof_axes as reserve
from .edit_crest_weights import write_atomic_npz
from .evaluate_roof_crests import read
from .evaluate_valley_network import layers
from .fit_fold_endpoints import WORK as OLD
from .fit_fold_endpoints import iterator, jobs
from .fit_parallel_folds import controls
from .fit_valley_network import case_keys
from .measure_line_continuity import CLASSES
from .prepare_direct_valleys import digest
from .train_valley_branches import export

WORK = reserve.WORK
REPORT = WORK.parents[1] / "docs/mooroolbark-residential/roof-pair-axes-v18"


def perturb(frame, refs, rng):
    for kind in model.TYPES:
        axes = np.asarray(refs[kind], float).reshape(-1, 2, 2)
        eligible = np.flatnonzero(np.linalg.norm(axes[:, 1] - axes[:, 0], axis=1) * frame.g >= 2.5)
        if not len(eligible):
            continue
        ref = axes[rng.choice(eligible)]
        u, length = model.continuity.unit(ref)
        n = model.continuity.perpendicular(u)
        # Sample both bracketing errors and off-centre alternatives. Include a minority
        # with both on the same side so a midpoint is not automatically correct.
        family = rng.choice(3)
        gap = rng.uniform(0.43, 1.32)
        left = (
            rng.uniform(-0.16, 0.16)
            if family == 0
            else -rng.uniform(0.28, 0.73) * gap
            if family == 1
            else rng.uniform(0.18, 0.60)
        )
        sign = rng.choice([-1.0, 1.0])
        lines = []
        for j, offset in enumerate((left, left + gap)):
            fraction = np.array([rng.uniform(-0.03, 0.07), rng.uniform(0.93, 1.03)])
            if j and rng.random() < 0.62:
                fraction[0] += rng.uniform(0.12, 0.40)
            drift = rng.uniform(-0.18, 0.18, 2) if not j else rng.uniform(-0.38, 0.38, 2)
            xy = (
                ref[0]
                + (fraction * length)[:, None] * u
                + ((offset + drift) * sign / frame.g)[:, None] * n
            )
            lines.append(
                dict(
                    id=str(j),
                    kind=kind,
                    points=xy.tolist(),
                    score=rng.uniform(0.46, 0.96),
                    source=rng.choice(["directRoofCrests", "editedRoofCrestWeights"])
                    if kind == "ridge"
                    else "directValleyNet",
                )
            )
        if all(frame.safe.covers(LineString(line["points"])) for line in lines):
            yield dict(lines=lines, apexes=[])


def match_labels(axes, refs, g, classify, group, true_pair):
    kind = group["lines"][axes.indices[0]]["kind"]
    refs = (np.asarray(refs[kind], float) * g).reshape(-1, 2, 2)
    original = np.asarray([group["lines"][i]["points"] for i in axes.indices]) * g
    target = {i for i, _ in line_match_pairs(refs.tolist(), original.tolist())}
    distinct = true_pair or len(target) > 1
    out = []
    for action in axes.axes:
        pts = action.points * g
        hits = [i for i, _ in line_match_pairs(refs.tolist(), [pts.tolist()])]
        if distinct:
            out.append((0, 0.0))
        elif hits and (not target or hits[0] in target):
            truth = model.oriented(refs[hits[0]], model.continuity.unit(pts)[0])
            span = min(np.linalg.norm(pts[1] - pts[0]), np.linalg.norm(truth[1] - truth[0])) / max(
                np.linalg.norm(pts[1] - pts[0]), np.linalg.norm(truth[1] - truth[0]), 0.01
            )
            forward = model.corridor_distance(pts, truth, 1.0)[0]
            reverse = model.corridor_distance(truth, pts, 1.0)[0]
            distance = (forward + reverse) / 2
            quality = 0.68 * np.exp(-distance / 0.38) + 0.32 * span
            out.append((1, quality))
        elif (
            classify is not None
            and not target
            and not hits
            and int(classify([action.points])[0]) in (-1, CLASSES[kind])
        ):
            out.append((-1, 0.0))
        else:
            out.append((0, 0.0))
    return out


def collect(job):
    cv2.setNumThreads(1)
    binding = [digest(model.__file__), digest(__file__), digest(model.parent.REGISTRATION)]
    path = WORK / "train" / ("-".join(job) + ".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["binding"].tolist() == binding:
                return
    x, y, r, origin, ids = [], [], [], [], []
    for uid, img, roof, g, refs, clf, base in iterator("train", job):
        ids.append(case_keys(job, [uid])[0])
        frame = model.optical.Aerial(img, roof, g)
        rng = np.random.default_rng(
            int(hashlib.sha256((uid + "18-axis").encode()).hexdigest()[:16], 16)
        )
        seen = set()

        def add(graph, pair, source, seen=seen, frame=frame, refs=refs, g=g, clf=clf):
            a, b = [graph["lines"][i] for i in pair.indices]
            if a["kind"] != b["kind"] or a["kind"] not in model.TYPES:
                return
            k = (
                source,
                a["kind"],
                tuple(
                    sorted((tuple(np.array(a["points"]).flat), tuple(np.array(b["points"]).flat)))
                ),
            )
            if k in seen:
                return
            seen.add(k)
            choices = model.proposals(frame, graph, pair)
            if choices is None:
                return
            labels = match_labels(choices, refs, g, clf, graph, source == 2)
            for action, (safe, quality) in zip(choices.axes, labels, strict=True):
                if safe < 0:
                    continue
                x.append(action.features)
                y.append(safe)
                r.append(quality)
                origin.append(source)

        for graph in layers(base).values():
            for pair in model.pair_model.inspect(graph, frame):
                add(graph, pair, 0)
        if clf is None:
            graph, pairs, real = controls(frame, refs, rng)
            for pair in pairs:
                if pair.indices in real:
                    add(graph, pair, 2)
        if clf is None or rng.random() < 0.4:
            for graph in perturb(frame, refs, rng):
                for pair in model.pair_model.inspect(graph, frame):
                    add(graph, pair, 1)
    write_atomic_npz(
        path,
        dict(
            binding=binding,
            x=np.asarray(x, np.float32).reshape(-1, len(model.AXIS_FEATURES)),
            y=np.asarray(y, np.uint8),
            q=np.asarray(r, np.float32),
            source=np.asarray(origin, np.uint8),
            ids=np.asarray(ids, str).reshape(-1, 2),
        ),
    )
    print(job, len(ids), len(x), flush=True)


def fit(workers):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    (WORK / "train").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(collect, jobs("train")))
    chunks = []
    for j in jobs("train"):
        with np.load(WORK / "train" / ("-".join(j) + ".npz"), allow_pickle=False) as v:
            chunks.append({k: v[k] for k in ("x", "y", "q", "source", "ids")})
    x, y, q, source, ids = (
        np.concatenate([c[k] for c in chunks]) for k in ("x", "y", "q", "source", "ids")
    )
    frozen = read(OLD / "fit.json")["ids"]
    if sorted(map(tuple, ids.tolist())) != sorted(map(tuple, frozen)):
        raise ValueError("Training geography changed")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite observations")
    # Survey neighbours are measured negatives, synthetic bracketing examples are secondary.
    weights = np.choose(source, [1.0, 0.46, 3.5])
    kwargs = dict(
        learning_rate=0.075,
        max_iter=145,
        max_leaf_nodes=13,
        min_samples_leaf=28,
        l2_regularization=2.5,
        early_stopping=False,
        random_state=18,
    )
    output = {}
    with threadpool_limits(1):
        for key, est, target in (
            ("safe", HistGradientBoostingClassifier(**kwargs), y),
            ("quality", HistGradientBoostingRegressor(**kwargs), q),
        ):
            est.fit(x, target, sample_weight=weights)
            forest = export(est)
            output.update({key + "_" + k: v for k, v in forest.items()})
            probe = x[:: max(1, len(x) // 200)]
            expected = est.predict_proba(probe)[:, 1] if key == "safe" else est.predict(probe)
            if not np.allclose(
                model.forest_score(probe, forest, key == "safe"), expected, rtol=1e-7, atol=1e-8
            ):
                raise ValueError("Portable axis model differs from training")
    dst = WORK / "weights.npz"
    write_atomic_npz(dst, output)
    atomic_json(
        WORK / "fit.json",
        dict(
            weights=digest(dst),
            trainingCode=digest(__file__),
            model=digest(model.__file__),
            roofs=len(ids),
            rows=len(x),
            trainIds=model.pair_model.sha(json.dumps(sorted(ids.tolist())).encode()),
            examples={
                str(i): dict(safe=int(y[source == i].sum()), total=int((source == i).sum()))
                for i in range(3)
            },
        ),
    )
    print("Fitted", len(ids), len(x), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    fit(p.parse_args().workers)
