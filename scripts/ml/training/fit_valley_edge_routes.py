"""Cross-fit image proposals and learn which complete endpoint pairs to draw."""

import argparse
import hashlib
import inspect
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import valley_edge_junction as model
from ..scene_training import atomic_json
from . import train_valley_edge_field as neural
from . import valley_edge_data as data
from . import valley_span_metrics as metric
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays
from .train_valley_branches import export


def tube_fraction(a, b):
    """Fraction of each row of a inside each flat-ended half-metre tube around b."""
    delta = a[:, 1] - a[:, 0]
    direction = b[:, 1] - b[:, 0]
    length = np.linalg.norm(direction, axis=1)
    direction /= np.maximum(length[:, None], 1e-8)
    offset = a[:, None, 0] - b[None, :, 0]
    lo, hi = np.zeros(offset.shape[:2]), np.ones(offset.shape[:2])
    for start, change, lower, upper in (
        (np.einsum("ijk,jk->ij", offset, direction), delta @ direction.T, 0, length),
        (model.cross(offset, direction), model.cross(delta[:, None], direction), -0.5, 0.5),
    ):
        parallel = abs(change) < 1e-8
        den = np.where(parallel, 1, change)
        first, last = (lower - start) / den, (upper - start) / den
        invalid = parallel & ((start < lower) | (start > upper))
        lo = np.maximum(lo, np.where(parallel, 0, np.minimum(first, last)))
        hi = np.minimum(hi, np.where(invalid, -1, np.where(parallel, 1, np.maximum(first, last))))
    return np.maximum(0, hi - lo)


def distances(points, segments):
    delta = segments[:, 1] - segments[:, 0]
    v = points[:, None] - segments[None, :, 0]
    t = np.clip(np.einsum("ijk,jk->ij", v, delta) / np.maximum((delta**2).sum(1), 1e-9), 0, 1)
    return np.linalg.norm(v - t[..., None] * delta, axis=2)


def agreement(refs, candidates):
    a, b = (np.asarray(v, dtype=float).reshape(-1, 2, 2) for v in (refs, candidates))
    lr, lp = (np.linalg.norm(x[:, 1] - x[:, 0], axis=1) for x in (a, b))
    theta = abs((a[:, 1] - a[:, 0]) @ (b[:, 1] - b[:, 0]).T) / np.maximum(lr[:, None] * lp, 1e-8)
    nearest_short = np.where(
        lr[:, None] <= lp,
        np.maximum(distances(a[:, 0], b), distances(a[:, 1], b)),
        np.maximum(distances(b[:, 0], a), distances(b[:, 1], a)).T,
    )
    shares = np.minimum(tube_fraction(a, b), tube_fraction(b, a).T)
    score = np.where(
        (theta >= np.cos(np.deg2rad(10))) & (nearest_short <= 0.5) & (shares >= 0.5), shares, 0.0
    )
    return score


def labels(row, opts):
    gm = row["metres"]
    refs = np.array([v["points"] for v in row["valleys"]]).reshape(-1, 2, 2) * gm
    hard = np.array([v["hard"] for v in row["valleys"]], bool)
    old = [q for q in row["lines"] if q["kind"] == "valley"]
    current = np.array([q["points"] for q in old]).reshape(-1, 2, 2) * gm
    new = np.array([q["points"] for q in opts]).reshape(-1, 2, 2) * gm
    prev, prop = agreement(refs, current), agreement(refs, new)
    benefit, full = np.zeros(len(opts), bool), np.zeros(len(opts), bool)
    old_ids = {q["id"]: i for i, q in enumerate(old)}
    for j, q in enumerate(opts):
        before = prev.max(1, initial=0)
        after = before.copy()
        if q["old"] is not None:
            after = np.delete(prev, old_ids[q["old"]], axis=1).max(1, initial=0)
        after = np.maximum(after, prop[:, j])
        gain = (
            ((after > 0) & (before == 0))
            | ((after >= 0.9) & (before < 0.9))
            | ((after > before + 0.095) & (before > 0))
        )
        loss = ((before > 0) & (after == 0)) | ((before >= 0.9) & (after < 0.9))
        if q["old"] is None:
            gain = (after > 0) & (before == 0)
        benefit[j] = gain.any() and not loss.any()
        full[j] = (prop[:, j] >= 0.9).any()
    best = prop.max(1, initial=0)
    return np.stack([benefit, full], axis=1), dict(
        hard=int(hard.sum()),
        matched=int(((best > 0) & hard).sum()),
        full=int(((best >= 0.9) & hard).sum()),
        marked=len(refs),
        anyRoute=int((best > 0).sum()),
        anyFull=int((best >= 0.9).sum()),
    )


def cache_path(job):
    split, tile = job
    stage = "all" if split == "validation" else f"fold{neural.tile_group(tile)}"
    key = (
        model.digest(model.field.__file__)[:12]
        + "-"
        + model.digest(neural.model_path(stage))[:12]
        + "-"
        + hashlib.sha256(
            "".join(
                inspect.getsource(f)
                for f in (
                    labels,
                    agreement,
                    tube_fraction,
                    distances,
                    build,
                    model.cross,
                    model.maxima,
                    model.nearest,
                    model.stop_nodes,
                    model.optical,
                    model.rim_segments,
                    model.affinity,
                    model.bank,
                    model.native_features,
                )
            ).encode()
        ).hexdigest()[:12]
    )
    return data.WORK / "bank" / key / f"{split}-{tile}", stage


def build(job):
    path, stage = cache_path(job)
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = data.paths(*job)
    rows = saved(spec[1])
    if job[1] in json.loads((data.WORK / (stage + "-fit.json")).read_bytes())["tiles"]:
        raise ValueError(
            "Roof was seen by the endpoint network used to generate its training features"
        )
    with np.load(spec[0], allow_pickle=False) as f:
        chips = f["chips"]
    labels_source = data.fit.train.dev.train.data.labels.crests
    folder, spec_tile = labels_source.bern_sets()[job[1]]
    group = {r["id"] for r in rows}
    frames = (v for v in labels_source.registered_roofs(folder, job[1], spec_tile) if v[0] in group)
    entries, xs, ys = [], [], []
    for r, chip, (uid, im, outline, gsd, _, _) in zip(rows, chips, frames, strict=True):
        if uid != r["id"]:
            raise ValueError("Registered aerial and development target do not match")
        origin, step = np.asarray(r["origin"]), r["step"]
        prior_graph, key = data.fit.run.batch.previous(uid, im, outline, gsd)
        if r["input"] != key:
            raise ValueError("Original image registration no longer agrees")
        graph = model.baseline.compute(
            im,
            outline,
            gsd,
            prior_graph,
            data.fit.run.options(uid, im, outline, gsd, prior_graph, key),
        )
        surface = model.baseline.parent.Surface(im, outline, gsd, graph)
        opts, x = model.bank(
            chip,
            Polygon(r["ring"], r["holes"]),
            r["metres"],
            r["lines"],
            r["apexes"],
            model.field.fields(chip, neural.model_path(stage)),
        )
        x = model.native_features(x, opts, surface, origin, step)
        y, counts = labels(r, opts)
        entries.append(dict(id=r["id"], options=opts, counts=counts))
        if len(opts):
            xs.append(x)
            ys.append(y)
    compressed(path.with_suffix(".json.gz"), entries)
    np.savez_compressed(path.with_suffix(".npz"), x=np.concatenate(xs), y=np.concatenate(ys))
    print(
        job,
        len(rows),
        sum(len(x) for x in xs),
        {k: sum(r["counts"][k] for r in entries) for k in entries[0]["counts"]},
        flush=True,
    )


def read(split):
    rows, xx, yy = [], [], []
    for job in data.jobs():
        if job[0] != split:
            continue
        path, _ = cache_path(job)
        spec = saved(data.paths(*job)[1])
        opts = saved(path.with_suffix(".json.gz"))
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
            xx.append(f["x"])
            yy.append(f["y"])
        for a, b in zip(spec, opts, strict=True):
            if a["id"] != b["id"]:
                raise ValueError("Wrong source geometry")
            rows.append(
                {
                    **b,
                    "truth": np.array([q["points"] for q in a["valleys"]]).reshape(-1, 2, 2)
                    * a["metres"],
                    "base": [q for q in a["lines"] if q["kind"] == "valley"],
                    "gm": a["metres"],
                    "tile": job[1],
                }
            )
    return rows, np.concatenate(xx), np.concatenate(yy)


def fit():
    rows, x, y = read("train")
    magnitudes = np.concatenate(
        [np.full(len(r["options"]), 1 / max(1, len(r["options"]) / 45) ** 0.4) for r in rows]
    )
    weights = {}
    for i, key in enumerate(("benefit", "full")):
        target = y[:, i]
        pos = magnitudes[target].sum()
        multiplier = np.sqrt(magnitudes[~target].sum() / max(1, pos))
        clf = HistGradientBoostingClassifier(
            max_iter=160,
            max_leaf_nodes=15,
            max_depth=5,
            min_samples_leaf=25,
            learning_rate=0.075,
            l2_regularization=6,
            early_stopping=False,
            random_state=3610 + i,
        )
        with threadpool_limits(limits=3):
            clf.fit(x, target, sample_weight=magnitudes * np.where(target, multiplier, 1))
        w = export(clf)
        if not np.allclose(
            clf.predict_proba(x[::101])[:, 1], model.probabilities(x[::101], w), atol=1e-6
        ):
            raise ValueError("Exported ranker differs")
        weights.update({key + "_" + k: v for k, v in w.items()})
    save_arrays(model.WEIGHTS, **weights)
    return rows


def grades(row, ids):
    fake = row["options"]
    replaced = {fake[i]["old"] for i in ids}
    lines = [q["points"] for q in row["base"] if q["id"] not in replaced] + [
        fake[i]["points"] for i in ids
    ]
    measure = metric.measure(
        row["truth"].tolist(), (np.array(lines).reshape(-1, 2, 2) * row["gm"]).tolist()
    )
    return measure


def calibrate(train):
    rows, x, _ = read("validation")
    with np.load(model.WEIGHTS) as f:
        weights = dict(f)
    score = model.scores(x, weights)
    blocks = np.split(score, np.cumsum([len(r["options"]) for r in rows])[:-1])
    chips, images = data.read("validation")
    if [r["id"] for r in rows] != [r["id"] for r in images]:
        raise ValueError("Wrong calibration photographs for independent verification")
    for i, (chip, r, source) in enumerate(zip(chips, rows, images, strict=True)):
        r["options"], blocks[i] = model.reviewed_scores(
            chip,
            r["options"],
            r["gm"],
            blocks[i],
            source["lines"],
            Polygon(source["ring"], source["holes"]),
        )
    base = [grades(r, ()) for r in rows]
    tp = sum(len(b["matches"]) for b in base)
    drawn = sum(b["drawn"] for b in base)
    marked = sum(b["marked"] for b in base)

    def f1(hits, total_drawn):
        return 2 * hits / max(1, marked + total_drawn)

    baseline_f1 = f1(tp, drawn)
    cache = {}
    trials = []
    # Select one policy on two separate calibration tiles. Neither benchmark is read here.
    for anchored, a, b, advance in product(
        (False, True),
        (0.34, 0.40, 0.46, 0.50, 0.52, 0.55, 0.60, 0.68, 0.78, 1.01),
        (0.32, 0.42, 0.48, 0.54, 0.64, 0.78, 1.01),
        (0, 0.09),
    ):
        rule = dict(add=a, replace=b, limit=2, anchored=anchored, paired=max(0.28, a - advance))
        delta = {}
        for k, (r, s) in enumerate(zip(rows, blocks, strict=True)):
            # Only high-scoring rows can affect choose. This makes geographic calibration cheap.
            idx = np.flatnonzero(s >= min(a, b, rule["paired"]))
            selected = model.choose([r["options"][i] for i in idx], s[idx], rule, r["gm"])
            ids = tuple(sorted(int(idx[i]) for i in selected))
            if not ids:
                continue
            ck = (k, ids)
            if ck not in cache:
                cache[ck] = metric.delta(base[k], grades(r, ids))
            delta.setdefault(r["tile"], np.zeros(7))
            delta[r["tile"]] += cache[ck]
        outcomes = sum(delta.values(), np.zeros(7))
        hit, fp, full, ends, length, unsupported, lost = outcomes
        # Prefer more recovered marks than new false drawings. The fallback is a
        # coverage trial only when both geographic calibration tiles retain line recall.
        strict = hit > 0 and full >= 0 and length > 0 and fp <= 0.70 * hit and lost == 0
        gain_f1 = f1(tp + hit, drawn + hit + fp) - baseline_f1
        valid = (
            hit > 0
            and full >= 0
            and length > 0
            and gain_f1 > 0
            and all(q[0] >= 0 and q[2] >= 0 and q[4] >= -0.1 for q in delta.values())
        )
        utility = (
            400 * gain_f1
            + 0.55 * full
            + 0.18 * ends
            + 0.08 * length
            - 0.035 * unsupported
            - 1.5 * lost
        )
        trials.append(
            dict(
                rule=rule,
                delta=outcomes.tolist(),
                tiles={t: v.tolist() for t, v in delta.items()},
                valid=bool(valid),
                strict=bool(strict),
                f1Gain=float(gain_f1),
                utility=float(utility),
            )
        )
    eligible = (
        [x for x in trials if x["valid"] and x["strict"]]
        or [x for x in trials if x["valid"]]
        or [x for x in trials if x["rule"]["add"] > 1 and x["rule"]["replace"] > 1]
    )
    best = max(
        eligible,
        key=lambda r: (r["utility"], -r["delta"][1], r["rule"]["add"] + r["rule"]["replace"]),
    )
    card = dict(
        version=model.VERSION,
        code=model.digest(model.__file__),
        fieldCode=model.digest(model.field.__file__),
        verifierCode=model.digest(model.valley_section_verifier.__file__),
        verifier=model.digest(model.VERIFIER),
        network=model.digest(model.NETWORK),
        weights=model.digest(model.WEIGHTS),
        parent=model.digest(model.baseline.CARD),
        rules=best["rule"],
        trainingTargets=1191,
        validationRoofs=len(rows),
    )
    atomic_json(model.CARD, card)

    def counts(group):
        return {k: sum(r["counts"][k] for r in group) for k in group[0]["counts"]}

    report = dict(
        endpoints={
            s: json.loads((data.WORK / (s + "-fit.json")).read_bytes()) for s in neural.STAGES
        },
        sections=json.loads((data.WORK / "sections-fit.json").read_bytes()),
        calibrationBaselineF1=baseline_f1,
        registration=model.digest(model.CARD),
        trainingInputs=model.digest(data.OUT / "training-inputs.json"),
        trainingRoofs=len(train),
        crossFittedCandidates=counts(train),
        validationCandidates=counts(rows),
        calibration=best,
        calibrationTrials=trials,
    )
    atomic_json(data.OUT / "training.json", report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("crossFittedCandidates", "validationCandidates", "calibration")
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("banks", "rank", "fit", "calibrate"))
    args = p.parse_args()
    if args.stage == "banks":
        with ProcessPoolExecutor(7, initializer=data.fit.train.dev.init) as pool:
            list(pool.map(build, data.jobs()))
    elif args.stage == "rank":
        fit()
    elif args.stage == "fit":
        calibrate(fit())
    else:
        calibrate(read("train")[0])
