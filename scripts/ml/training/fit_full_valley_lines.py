"""Fit paired line comparisons on training roofs and select a cutoff on separate calibration roofs."""

import argparse
import hashlib
import inspect
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product

import numpy as np
from shapely.geometry import LineString
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .. import valley_full_span as model
from ..scene_training import atomic_json
from . import valley_span_metrics as metric
from . import valley_span_roster as source
from . import valley_span_support as support
from .prepare_parallel_folds import compressed, saved
from .train_valley_branches import export

run = source.run
train = run.train
PACK = source.earlier.OUT / "training-replacement-pairs.json.gz"
OUT, WORK = source.OUT, source.WORK
digest = model.earlier.digest


@cache
def pack():
    if (
        digest(PACK)
        != source.earlier.read(source.earlier.OUT / "replacement-training-summary.json")["rows"]
    ):
        raise ValueError("Source training pairs changed")
    return {r["id"]: r for r in saved(PACK)}


@cache
def dataset_key():
    extraction = [
        model.Surface,
        model.directions,
        model.crossing,
        model.line_key,
        perturbed,
        alternatives,
        collect,
    ]
    recipe = hashlib.sha256("".join(inspect.getsource(f) for f in extraction).encode()).hexdigest()
    return "-".join(
        [recipe[:12], *(digest(p)[:12] for p in (support.__file__, metric.__file__, PACK))]
    )


def cache_path(job):
    split, (tile, _), part = job
    return WORK / "development" / dataset_key() / f"{split}-{tile}-{part}.json.gz"


@cache
def reserved_ids():
    from . import evaluate_full_valley_lines as evaluation

    return (
        set(pack())
        | {uid for _, uid in evaluation.roster()}
        | set(source.earlier.read(run.OUT / "calibration.json")["validationRoofs"])
        | {uid for _, city, uid in run.old.drawings() if city == "Bern"}
        | set(train.previous.draws())
        | set(train.previous.last.draws())
    )


@cache
def extension_ids():
    return source.earlier.read(OUT / "additional-training-roofs.json")


def reserve_training(tile):
    source_dir, spec = train.dev.train.data.labels.crests.bern_sets()[tile]
    groups = [[], []]
    labels = train.dev.train.data.labels
    skip = reserved_ids()
    for uid, _, _, g, shift, tri in labels.crests.registered_roofs(source_dir, tile, spec):
        if uid not in skip:
            labels_ = labels.swiss_lines(tri, g, shift)
            groups[int(bool(len(labels_["valley"])))].append(uid)
    for group in groups:
        group.sort(key=lambda uid: hashlib.sha256(("whole-valley-train/" + uid).encode()).digest())
    # Oversample measured valleys for the rare actions while retaining roofs
    # with convincing false creases. Field evaluation uses unfiltered rosters.
    return tile, {"valley": groups[1][:210], "other": groups[0][:60]}


def training_extension(tile, part):
    labels = train.dev.train.data.labels
    pools = extension_ids()[tile]
    selected = set(sorted(pools["valley"] + pools["other"])[part::4])
    folder, spec = labels.crests.bern_sets()[tile]
    for uid, im, roof, g, shift, tri in labels.crests.registered_roofs(folder, tile, spec):
        if uid in selected:
            yield uid, im, roof, g, labels.swiss_lines(tri, g, shift), None


def jobs(split):
    if split == "additional":
        return [
            ("additional", (tile, "bern"), part)
            for tile in sorted(extension_ids())
            for part in range(4)
        ]
    return train.parts(split)


def perturbed(surface, truth, other_folds, rng):
    examples, labels = [], []
    other = [other_folds[i] for i in rng.permutation(len(other_folds))[: min(3, 1 + len(truth))]]
    for ref, is_valley in [*((v, True) for v in truth), *((v, False) for v in other)]:
        ref = np.array(ref)
        direction, length = model.continuity.unit(ref)
        if length < 2.4:
            continue
        # Supervise continuations of truncated survey seams, plus complete seams
        # for which extension into the next plane would be an error.
        right_cut, left_cut = rng.uniform(0.07, 0.43, 2)
        for fraction, left in (
            (right_cut, 0.0),
            (right_cut * 0.75, left_cut * 0.75),
            (0.0, left_cut),
        ):
            short = np.stack(
                [ref[0] + direction * left * length, ref[1] - direction * fraction * length]
            )
            if np.linalg.norm(short[1] - short[0]) < 1.1:
                continue
            before, after = (short / surface.g).tolist(), (ref / surface.g).tolist()
            examples.append(dict(old="training", family="extend", previous=before, points=after))
            labels.append((1, 0) if is_valley else (0, 1))
            if not is_valley:
                continue
            past = ref.copy()
            past[1 if fraction else 0] += (
                direction * (1 if fraction else -1) * min(3.0, rng.uniform(0.08, 0.48) * length)
            )
            if surface.roof.buffer(0.035).covers(LineString(past)):
                examples.append(
                    dict(
                        old="training",
                        family="extend",
                        previous=after,
                        points=(past / surface.g).tolist(),
                    )
                )
                labels.append((0, 1))
    return examples, labels


def alternatives(qs, base, g, truth):
    lines = {
        r["id"]: (np.asarray(r["points"]) * g).tolist()
        for r in base["lines"]
        if r["kind"] == "valley"
    }
    before = metric.measure(truth, list(lines.values()))
    shifts = []
    for q in qs:
        after = [p for k, p in lines.items() if k != q["old"]]
        after.append((np.asarray(q["points"]) * g).tolist())
        shifts.append(metric.delta(before, metric.measure(truth, after)).round(5).tolist())
    return shifts


def collect(job):
    split, (tile, area), part = job
    dest = cache_path(job)
    if dest.exists():
        return
    istrain = split != "validation"
    if istrain:
        with (
            np.load(train.study.WORK / ("eave-without-" + tile + ".npz")) as fe,
            np.load(train.study.WORK / ("routes-without-" + tile + ".npz")) as fr,
        ):
            eave, routes = dict(fe), dict(fr)
    allowed = (
        set(pack())
        if split == "train"
        else set(source.earlier.read(run.OUT / "calibration.json")["validationRoofs"])
    )
    rows = []
    frames = (
        training_extension(tile, part)
        if split == "additional"
        else train.dev.development((tile, area), split, part)
    )
    for uid, image, roof, g, ref, _ in frames:
        if split != "additional" and uid not in allowed:
            continue
        base, key = train.batch.previous(uid, image, roof, g)
        truth = (np.array(ref["valley"]).reshape(-1, 2, 2) * g).tolist()
        if split == "train" and (
            pack()[uid]["input"] != key or pack()[uid]["surveyValleysM"] != truth
        ):
            raise ValueError("A training pair has different pixels or marks")
        raw = (
            model.policy.base.options(image, roof, g, base, eave, routes)
            if istrain
            else run.options(uid, image, roof, g, base, key)
        )
        surface = model.Surface(image, roof, g, base)
        qs = surface.offers(raw)
        delta = alternatives(qs, base, g, truth)
        x = surface.features(qs)
        item = dict(id=uid, tile=tile, input=key, options=qs, x=x.tolist(), delta=delta)
        if istrain:
            exact = pack()[uid]["pairs"] if split == "train" else []
            paired = [
                dict(
                    old=q["previousId"],
                    family="replace",
                    previous=q["previous"],
                    points=q["replacement"],
                )
                for q in exact
            ]
            xy = surface.features(paired)
            others = [(np.asarray(p) * g).tolist() for k in ("hip", "ridge") for p in ref[k]]
            augmented, tags = perturbed(
                surface, truth, others, np.random.default_rng(int(key[:12], 16))
            )
            xx = surface.features(augmented)
            sx, sy = support.examples(surface, ref, qs, np.random.default_rng(int(key[-12:], 16)))
            item.update(
                pairX=xy.tolist(),
                pairY=[q["label"] for q in exact],
                augX=xx.tolist(),
                augY=tags,
                supportX=sx,
                supportY=sy,
            )
        else:
            item.update(
                g=g,
                truth=truth,
                old={r["id"]: r["points"] for r in base["lines"] if r["kind"] == "valley"},
            )
        rows.append(item)
    compressed(dest, rows)
    print(split, tile, part, len(rows), sum(len(r["options"]) for r in rows), flush=True)


def train_heads(rows):
    xs, ys, ws = [], [], []
    for r in rows:

        def add(x, y, w):
            if x:
                xs.extend(x)
                ys.extend(y)
                ws.extend([w] * len(x))

        add(r["x"], [metric.supervise(d) for d in r["delta"]], 1 / max(1, len(r["x"]) / 18) ** 0.5)
        classes = {
            "use replacement": (1, 0),
            "keep original": (0, 1),
            "tradeoff": (0, 1),
            "indistinguishable": (0, 0),
        }
        add(r["pairX"], [classes[k] for k in r["pairY"]], 2.0)
        add(r["augX"], r["augY"], 0.18)
    x, y, w = np.array(xs, np.float32), np.array(ys), np.array(ws)
    sx = np.array([x for r in rows for x in r["supportX"]], np.float32)
    sy = np.array([y for r in rows for y in r["supportY"]])
    sw = np.concatenate(
        [np.full(len(r["supportX"]), 1 / max(1, len(r["supportX"]) / 50) ** 0.5) for r in rows]
    )
    out = {}
    for i, (name, features, target, weights_) in enumerate(
        (
            ("better", x, y[:, 0], w),
            ("worse", x, y[:, 1], w),
            ("onValley", sx, sy[:, 0], sw),
            ("complete", sx, sy[:, 1], sw),
        )
    ):
        # Normalise weights per class so rare correct changes remain learnable.
        pos = weights_[target == 1].sum()
        multiplier = np.sqrt(weights_[target == 0].sum() / max(1, pos))
        eff = weights_ * np.where(target, multiplier, 1.0)
        clf = HistGradientBoostingClassifier(
            max_iter=92,
            max_leaf_nodes=11,
            max_depth=4,
            min_samples_leaf=19,
            learning_rate=0.07,
            l2_regularization=5,
            early_stopping=False,
            random_state=3503 + i,
        )
        with threadpool_limits(limits=2):
            clf.fit(features, target, sample_weight=eff)
            weights = export(clf)
            if not np.allclose(
                clf.predict_proba(features[::89])[:, 1],
                model.probabilities(features[::89], weights),
                atol=1e-6,
            ):
                raise ValueError("Exported span weights differ from the fitted model")
        out.update({name + "_" + k: v for k, v in weights.items()})
    out["evidenceWidth"] = np.array(sx.shape[1])
    # The same length change means different things for a new crease and a
    # nearly complete one. Fit the measured benefit separately for each action.
    observed = np.asarray([v for r in rows for v in r["x"]], np.float32)
    outcomes = np.asarray([d for r in rows for d in r["delta"]])
    for index, family in enumerate(model.FAMILIES):
        sel = observed[:, index] > 0.5
        features = observed[sel]
        hits, false, whole, tips, length, extra, lost = outcomes[sel].T
        gain = 2.5 * hits - 3 * false + 2.5 * whole + tips + length - 0.85 * extra - 2 * lost
        displacement = features[:, len(model.FAMILIES) + 8]
        scale = 1.5 + (features[:, -3 * sx.shape[1]] if family == "add" else displacement)
        target = np.tanh(gain / scale)
        reg = HistGradientBoostingRegressor(
            max_iter=75,
            max_leaf_nodes=7,
            max_depth=3,
            min_samples_leaf=12,
            learning_rate=0.07,
            l2_regularization=4,
            early_stopping=False,
            random_state=3530 + index,
        )
        with threadpool_limits(limits=2):
            reg.fit(features, target, sample_weight=np.where(target > 0.02, 3.0, 1.0))
            weights = export(reg)
            if not np.allclose(
                reg.predict(features[::41]), model.tree_scores(features[::41], weights)
            ):
                raise ValueError("Exported length-change weights differ from the fit")
        out.update({family + "_" + k: v for k, v in weights.items()})
    return out


def scored(rows, weights):
    out = []
    for r in rows:
        v = model.predictions(np.asarray(r["x"], np.float32), weights)
        out.append(
            dict(
                id=r["id"],
                tile=r["tile"],
                ranked=[
                    {**q, "delta": d, "scores": {k: float(a[i]) for k, a in v.items()}}
                    for i, (q, d) in enumerate(zip(r["options"], r["delta"], strict=True))
                ],
            )
        )
    return out


def assess(options, cut):
    chosen = [(tile, q) for tile, q in options if q["score"] >= cut]
    d = np.sum([q["delta"] for _, q in chosen], axis=0) if chosen else np.zeros(7)
    return dict(
        count=len(chosen), tiles=len({tile for tile, _ in chosen}), delta=d.round(4).tolist()
    )


def utility(d):
    hit, fp, full, tips, metres, extra, lost = d
    return (
        2.5 * hit - 3 * fp + 2.4 * full + tips + 0.22 * metres - 0.24 * max(0.0, extra) - 1.2 * lost
    )


def choose(validation, crossfit, family):
    def best(rows, mode):
        out = []
        for r in rows:
            one = max(
                (q for q in r["ranked"] if q["family"] == family),
                key=lambda q: q["scores"][mode],
                default=None,
            )
            if one is not None:
                out.append((r["tile"], {**one, "score": one["scores"][mode]}))
        return out

    results = []
    for mode in model.SCORE_MODES:
        val, training = best(validation, mode), best(crossfit, mode)
        for cut in (*np.linspace(-0.8, 0.95, 36), 2.0):
            v, t = assess(val, cut), assess(training, cut)

            def sound(d):
                hit, fp, whole, tips, length, _, lost = d
                return (
                    hit >= 0
                    and fp <= max(0, 0.5 * hit)
                    and whole >= 0
                    and tips >= 0
                    and length >= -0.03
                    and lost <= max(1, hit)
                )

            # With few changes on either side of the split, use pooled metres
            # and retain separate non-regression checks on both sets of roofs.
            length, extra = (v["delta"][j] + t["delta"][j] for j in (4, 5))
            viable = (
                cut == 2.0
                or v["count"] >= 1
                and t["count"] >= 2
                and t["tiles"] >= 2
                and sound(v["delta"])
                and sound(t["delta"])
                and extra <= max(1.5, 2.0 * length)
                and utility(v["delta"]) + utility(t["delta"]) > 0
                and max(v["delta"][2] + v["delta"][0], t["delta"][2] + t["delta"][0]) > 0
            )
            value = utility(v["delta"]) + 0.5 * utility(t["delta"])
            results.append(
                dict(
                    mode=mode,
                    cut=round(float(cut), 6),
                    count=v["count"],
                    delta=v["delta"],
                    crossValidation=t,
                    allowed=bool(viable),
                    value=round(float(value), 5),
                )
            )
    return max(
        (r for r in results if r["allowed"]), key=lambda r: (r["value"], -r["count"], r["cut"])
    ), results


def apply_rules(rows, rules, modes):
    applied = []
    for r in rows:
        options = [
            {**q, "score": q["scores"][modes[q["family"]]]}
            for q in r["ranked"]
            if q["scores"][modes[q["family"]]] >= rules[q["family"]]
        ]
        if options:
            applied.append(max(options, key=lambda q: q["score"]))
    combined = np.sum([q["delta"] for q in applied], axis=0) if applied else np.zeros(7)
    return len(applied), combined.round(4).tolist()


def joint_policy(validation, training, comparison):
    """Select one change per roof and grade the resulting drawing across all action types."""
    groups = (validation, training)
    choices = []
    for family in model.FAMILIES:
        enabled = []
        none = comparison[family]["chosen"] | {"cut": 2.0, "mode": "pair"}
        seen = set()
        trials = sorted(
            comparison[family]["trials"],
            key=lambda t: utility(t["delta"]) + 0.25 * utility(t["crossValidation"]["delta"]),
            reverse=True,
        )
        for q in trials:
            a, b = q["delta"], q["crossValidation"]["delta"]
            counts = (q["count"], q["crossValidation"]["count"])
            key = (*counts, *a, *b)
            if key in seen or counts[0] < 1 or counts[1] < 2:
                continue
            if any(d[0] < 0 or d[1] > max(1, d[0]) or d[4] < -0.05 for d in (a, b)):
                continue
            seen.add(key)
            enabled.append(q)
            if len(enabled) >= 8:
                break
        independent = comparison[family]["chosen"]
        if independent["cut"] < 2.0 and independent not in enabled:
            enabled.append(independent)
        choices.append([none, *enabled])

    def indexed(rows):
        out = {}
        for family, options in zip(model.FAMILIES, choices, strict=True):
            for q in options:
                mode, cut = q["mode"], q["cut"]
                value = np.full(len(rows), -np.inf)
                delta = np.zeros((len(rows), 7))
                for i, r in enumerate(rows):
                    best = max(
                        (x for x in r["ranked"] if x["family"] == family),
                        key=lambda x: x["scores"][mode],
                        default=None,
                    )
                    if best is not None and best["scores"][mode] >= cut:
                        value[i] = best["scores"][mode]
                        delta[i] = best["delta"]
                out[family, mode, cut] = (value, delta)
        return out

    indices = [indexed(g) for g in groups]

    def assess_set(settings, index):
        z = [index[f, q["mode"], q["cut"]] for f, q in zip(model.FAMILIES, settings, strict=True)]
        scores = np.stack([s for s, _ in z])
        selected = scores.argmax(axis=0)
        return sum(d[(selected == i) & np.isfinite(s)].sum(axis=0) for i, (s, d) in enumerate(z))

    best, best_value = None, -np.inf
    considered = 0
    for settings in product(*choices):
        a, b = (assess_set(settings, index) for index in indices)
        considered += 1

        def admissible(d):
            hits, fp, full, tips, metres, extra, _ = d
            return (
                hits >= 0
                and fp <= 0
                and full >= 0
                and tips >= 0
                and metres >= -0.03
                and extra <= max(1.5, 1.35 * metres)
            )

        if not all(admissible(d) for d in (a, b)):
            continue
        v = utility(a) + 0.25 * utility(b)
        if v > best_value:
            best, best_value = settings, v
    rules = {family: q["cut"] for family, q in zip(model.FAMILIES, best, strict=True)}
    modes = {family: q["mode"] for family, q in zip(model.FAMILIES, best, strict=True)}
    return {**rules, "limit": 1}, modes, considered


def load_rows(split):
    return [r for j in jobs(split) for r in saved(cache_path(j))]


def fit():
    if (OUT / "drawing-seal.json").exists():
        raise ValueError("Drawings are already sealed for this checkpoint")
    rows, valid = load_rows("train") + load_rows("additional"), load_rows("validation")
    additional = {uid for z in extension_ids().values() for group in z.values() for uid in group}
    if additional & reserved_ids():
        raise ValueError("An additional training roof is part of another split")
    ids, dev = (
        set(pack()) | additional,
        set(source.earlier.read(run.OUT / "calibration.json")["validationRoofs"]),
    )
    if (
        len(rows) != len(ids)
        or {r["id"] for r in rows} != ids
        or len(valid) != len(dev)
        or {r["id"] for r in valid} != dev
        or ids & dev
        or sum(len(r["pairY"]) for r in rows) != 523
    ):
        raise ValueError("Expected disjoint training and calibration roofs and all 523 pairs")
    crossfit = []
    for tile in sorted({r["tile"] for r in rows}):
        train_items = [r for r in rows if r["tile"] != tile]
        held = [r for r in rows if r["tile"] == tile]
        crossfit.extend(scored(held, train_heads(train_items)))
    weights = train_heads(rows)
    np.savez_compressed(model.WEIGHTS, **weights)
    valid = scored(valid, weights)
    comparison = {}
    for fam in model.FAMILIES:
        best, options = choose(valid, crossfit, fam)
        comparison[fam] = dict(chosen=best, trials=options)
    rules, modes, considered = joint_policy(valid, crossfit, comparison)
    changed, combined = apply_rules(valid, rules, modes)
    cross_changed, cross_delta = apply_rules(crossfit, rules, modes)
    compressed(WORK / "scored-development.json.gz", {"validation": valid, "outOfTile": crossfit})
    report = dict(
        trainingRoofs=len(rows),
        trainingIds=sorted(ids),
        additionalTrainingRoofs=len(additional),
        additionalWithValleys=sum(len(z["valley"]) for z in extension_ids().values()),
        validationRoofs=len(valid),
        validationIds=sorted(dev),
        supportExamples=sum(len(r["supportY"]) for r in rows),
        crossFittedChanged=cross_changed,
        crossFittedDelta=cross_delta,
        originalPairs=sum(len(r["pairY"]) for r in rows),
        candidateComparisons=sum(len(r["x"]) for r in rows),
        truncatedAndOverrunExamples=sum(len(r["augY"]) for r in rows),
        candidateTypes=dict(Counter(q["family"] for r in rows for q in r["options"])),
        calibration=comparison,
        jointPoliciesCompared=considered,
        selectedActions={k: dict(mode=modes[k], cut=rules[k]) for k in model.FAMILIES},
        jointChanged=changed,
        jointDelta=combined,
        deltaFields=[
            "matches",
            "false",
            "full",
            "bothEnds",
            "coveredM",
            "unsupportedM",
            "previousMarkLost",
        ],
    )

    atomic_json(OUT / "training.json", report)
    atomic_json(
        model.CARD,
        dict(
            version=model.VERSION,
            code=digest(model.__file__),
            weights=digest(model.WEIGHTS),
            prior=model.earlier.registered(),
            pairs=digest(PACK),
            training=digest(OUT / "training.json"),
            rules=rules,
            scoreModes=modes,
        ),
    )
    print(
        json.dumps(
            {
                **{
                    k: v
                    for k, v in report.items()
                    if k not in ("trainingIds", "validationIds", "calibration")
                },
                "rules": rules,
                "calibration": {k: d["chosen"] for k, d in comparison.items()},
            }
        ),
        flush=True,
    )


def calibrate():
    if (OUT / "drawing-seal.json").exists():
        raise ValueError("This independent comparison is already sealed")
    cfg, _ = model.registered()
    report = source.earlier.read(OUT / "training.json")
    if cfg["training"] != digest(OUT / "training.json"):
        raise ValueError("Training record changed since fitting")
    scores = saved(WORK / "scored-development.json.gz")
    training, validation = scores["outOfTile"], scores["validation"]
    if any(
        {r["id"] for r in group} != set(report[key])
        for group, key in ((training, "trainingIds"), (validation, "validationIds"))
    ):
        raise ValueError("Recorded predictions have a different training split")
    rules, modes, compared = joint_policy(validation, training, report["calibration"])
    nv, dv = apply_rules(validation, rules, modes)
    nt, dt = apply_rules(training, rules, modes)
    updates = dict(
        jointChanged=nv,
        jointDelta=dv,
        crossFittedChanged=nt,
        crossFittedDelta=dt,
        jointPoliciesCompared=compared,
        selectedActions={k: dict(mode=modes[k], cut=rules[k]) for k in model.FAMILIES},
    )
    atomic_json(OUT / "training.json", {**report, **updates})
    atomic_json(
        model.CARD,
        {**cfg, "rules": rules, "scoreModes": modes, "training": digest(OUT / "training.json")},
    )
    print(json.dumps(updates), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("reserve-training", "collect", "fit", "calibrate"))
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    if args.stage == "reserve-training":
        tiles = sorted({j[1][0] for j in train.parts("train")})
        with ProcessPoolExecutor(args.workers, initializer=train.dev.init) as pool:
            result = dict(pool.map(reserve_training, tiles))
        path = OUT / "additional-training-roofs.json"
        if path.exists() and source.earlier.read(path) != result:
            raise ValueError("Registered training selection changed")
        if not path.exists():
            atomic_json(path, result)
        print(
            {k: {group: len(ids) for group, ids in r.items()} for k, r in result.items()},
            flush=True,
        )
    elif args.stage == "collect":
        with ProcessPoolExecutor(args.workers, initializer=train.dev.init) as pool:
            list(pool.map(collect, [*jobs("additional"), *jobs("train"), *jobs("validation")]))
    elif args.stage == "calibrate":
        calibrate()
    else:
        fit()
