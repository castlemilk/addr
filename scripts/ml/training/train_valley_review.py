"""Fit measured branch and within-roof comparisons on training geography and choose the two-check policy on validation only."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from .. import (
    fold_retrace as base,
)
from .. import (
    valley_branches as branch,
)
from .. import (
    valley_endpoints,
)
from .. import (
    valley_review_model as model,
)
from ..scene_training import atomic_json
from . import train_fold_retrace as nz
from .train_valley_branches import export
from .train_valley_endpoints import labeled_roofs, score_choices
from .valley_endpoint_cases import WORK as SNAPSHOTS
from .valley_endpoint_cases import batches, source_digest
from .valley_review_confirmation import WORK, checksum


def read(path):
    return json.loads(path.read_bytes())


def archive(key, region):
    data = read(SNAPSHOTS / f"{key}-{region}.json")
    if data["signature"] != dict(
        source=source_digest(key, region),
        model=base.model_identity(endpoints=False)["checkpointSha256"],
    ):
        raise ValueError("Unregistered aerial proposals")
    return data["roofs"]


def ballot_path(job):
    return WORK / (job[0] + "-" + job[1] + "-v6.npz")


def record(job):
    key, region = job
    saved = archive(*job)
    validating = job in batches("validation")
    features, outcomes, roofs = [], [], []
    for ident, photo, roof, g, refs, world, types in labeled_roofs(job):
        snap = saved[ident]
        tr = snap["trace"]
        rec = dict(id=ident, marked=len(refs), size=0)
        roofs.append(rec)
        candidate = model.compile_roof(
            snap["shortlist"], snap["previousSurvey"], tr, photo, roof, g, tr["lines"]
        )
        if candidate is None:
            continue
        rows, opts, inc, x = candidate
        fitted = valley_endpoints.refine(tr, photo, roof, g)
        actual = (
            valley_endpoints.fit_review_checks(rows, fitted, photo, roof, g)
            if validating
            else valley_endpoints.apply_to_checks(rows, fitted, g)
        )
        typed = [r for r in tr["lines"] if r["kind"] == "valley"]
        p = np.array([r["points"] for r in typed + actual])
        xy = world(p).tolist()
        classes = types(p)
        scorer = partial(
            score_choices, automatic=len(typed), refs=refs, coordinates=xy, labels=classes
        )
        before = scorer([])
        indiv = [scorer([i]) for i in range(len(rows))]
        y = np.column_stack(
            (
                [v[0] > before[0] for v in indiv],
                (np.isin(classes[len(typed) :], (0, 2)) & [v[0] == before[0] for v in indiv]),
                [max(0, v[2] - before[2]) for v in indiv],
            )
        )
        features.append(x)
        outcomes.append(y)
        rec.update(size=len(x))
        if validating:
            rec.update(options=opts, incumbent=inc, scores=[scorer(p) for p in opts])
    path = ballot_path(job)
    nz.save_arrays(
        path,
        x=np.vstack(features) if features else np.empty((0, 0)),
        y=np.vstack(outcomes) if outcomes else np.empty((0, 3)),
        roofs=np.array(json.dumps(roofs, separators=(",", ":"))),
        source=np.array(source_digest(*job)),
        compiler=np.array(checksum(Path(model.__file__))),
        endpointFit=np.array(
            checksum(Path(valley_endpoints.__file__)) if validating else "measured"
        ),
    )
    print("prepared", key, region, len(roofs), sum(r["size"] for r in roofs), flush=True)


def prepared(stage):
    output = []
    for job in batches(stage):
        with np.load(ballot_path(job), allow_pickle=False) as d:
            if str(d["source"]) != source_digest(*job) or str(d["compiler"]) != checksum(
                Path(model.__file__)
            ):
                raise ValueError("Different calibration inputs: " + job[0])
            if stage == "validation" and (
                "endpointFit" not in d
                or str(d["endpointFit"]) != checksum(Path(valley_endpoints.__file__))
            ):
                raise ValueError("Validation must score the served endpoints")
            x, y = d["x"], d["y"]
            roofs = json.loads(str(d["roofs"]))
        start = 0
        for rec in roofs:
            end = start + rec["size"]
            output.append((job, rec, x[start:end], y[start:end]))
            start = end
        if start != len(x):
            raise ValueError("Incomplete ballot")
    return output


def train():
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    train = prepared("train")
    val = prepared("validation")
    xs = []
    ys = []
    regions = []
    px = []
    py = []
    pw = []
    pr = []
    for job, _, x, y in train:
        if not len(x):
            continue
        xs.append(x)
        ys.append(y)
        reg = job[1] == "bern"
        regions.extend([reg] * len(x))
        i, j = model.indices(len(x))
        # Symmetric within-roof comparisons use actual extra reference branches and length,
        # without treating unmeasurable folds as confirmed errors.
        a, b = y[i], y[j]
        use = (a[:, 0] != b[:, 0]) | (
            (a[:, 0] == 1) & (b[:, 0] == 1) & (abs(a[:, 2] - b[:, 2]) > 1.0)
        )
        if not use.any():
            continue
        i, j = i[use], j[use]
        a, b = y[i], y[j]
        px.append(model.contrasts(x, i, j))
        py.extend(np.where(a[:, 0] != b[:, 0], a[:, 0] > b[:, 0], a[:, 2] > b[:, 2]))
        pw.extend(
            np.where(a[:, 0] != b[:, 0], 1.0, 0.55)
            * (1 + 0.35 * np.maximum(a[:, 1], b[:, 1]))
            / np.sqrt(len(i))
        )
        pr.extend([reg] * len(i))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    px = np.concatenate(px)
    par = {}

    def balanced(regions, w):
        reg = np.array(regions)
        w = np.array(w, dtype=float)
        for region in (reg, ~reg):
            w[region] *= 0.5 * len(w) / w[region].sum()
        return w

    def fit(prefix, x, y, weights, regression=False):
        cls = HistGradientBoostingRegressor if regression else HistGradientBoostingClassifier
        est = cls(
            max_iter=115,
            max_leaf_nodes=15,
            max_depth=5,
            min_samples_leaf=32,
            learning_rate=0.065,
            l2_regularization=3,
            early_stopping=False,
            random_state=2468,
        )
        est.fit(x, y, sample_weight=weights)
        pars = export(est)
        reducer = branch.tree_scores if regression else branch.probabilities
        expect = est.predict(x[::89]) if regression else est.predict_proba(x[::89])[:, 1]
        np.testing.assert_allclose(expect, reducer(x[::89], pars), rtol=1e-8)
        par.update({prefix + "_" + k: v for k, v in pars.items()})

    with threadpool_limits(limits=2):
        weights = balanced(regions, np.ones(len(x)))
        fit("hit", x, y[:, 0].astype(bool), weights)
        fit("wrong", x, y[:, 1].astype(bool), weights)
        fit("length", x, np.minimum(15, y[:, 2]), weights, True)
        fit("pair", px, np.array(py), balanced(pr, pw))

    def counts(data):
        return {
            place: dict(
                roofs=sum((j[1] == "bern") == swiss for j, *_ in data),
                valleys=sum(r["marked"] for j, r, *_ in data if (j[1] == "bern") == swiss),
            )
            for place, swiss in (("Bern", True), ("Christchurch", False))
        }

    calibration = calibrate(val, par)
    policy = calibration["selected"]["policy"]
    sha = nz.save_arrays(model.WEIGHTS, **par, policy=np.asarray(policy))
    atomic_json(
        model.WEIGHTS.with_suffix(".json"),
        dict(
            checkpointSha256=sha,
            features=x.shape[1],
            training=counts(train),
            validation=counts(val),
            measurements=len(x),
            matched=int(y[:, 0].sum()),
            wrong=int(y[:, 1].sum()),
            pairComparisons=len(py),
            trainAreas=batches("train"),
            validationAreas=batches("validation"),
            **calibration,
        ),
    )
    print("frozen", sha, calibration["baseline"], calibration["selected"], flush=True)


def calibrate(validation, par):
    # Vectorize checkpoint evaluation across all roofs; each comparison still belongs to one roof.
    records = [(j, r, x) for j, r, x, _ in validation if len(x)]
    ballots = model.batch_votes([x for _, _, x in records], par)
    sets = []
    for (j, r, _), ballot in zip(records, ballots, strict=True):
        signals = model.evidence_scores(ballot)
        pairs = np.array(r["options"])
        inc = r["incumbent"]
        res = np.array(r["scores"])
        delta = np.array([len(set(p) - set(inc)) for p in pairs])
        # Put incumbent first for deterministic tie agreement with the serving selector.
        ix = int(np.where(delta == 0)[0][0])
        order = [ix] + [k for k in range(len(res)) if k != ix]
        sets.append(
            (
                int(j[1] != "bern"),
                signals[pairs].sum(axis=1)[order],
                delta[order],
                res[order],
            )
        )
    baseline = np.zeros((2, 3))
    counts = np.zeros(2)
    for region, _, _, res in sets:
        baseline[region] += res[0]
        counts[region] += 1
    scales = np.maximum(baseline, 1)
    policies = []
    for fp in (0, 0.12, 0.32, 0.65):
        for lw in (0.035, 0.09, 0.20):
            for pref in (0, 0.25, 0.75, 1.6):
                for margin in (0, 0.035, 0.10, 0.20):
                    totals = np.zeros((2, 3))
                    swaps = 0
                    for region, s, d, res in sets:
                        best = int(np.argmax(s[:, :4] @ np.array([1, -fp, lw, pref]) - margin * d))
                        totals[region] += res[best]
                        swaps += int(d[best])
                    policies.append(
                        dict(
                            policy=[fp, lw, pref, margin],
                            regionalScores=totals.round(4).tolist(),
                            swaps=swaps,
                        )
                    )
    policies.append(dict(policy=[0, 0, 0, 100], regionalScores=baseline.round(4).tolist(), swaps=0))

    def gain(row):
        return (np.array(row["regionalScores"]) - baseline) / scales

    eligible = [
        row
        for row in policies
        if np.all(gain(row)[:, 0] >= -1e-7)
        and np.all(gain(row)[:, 1] <= 1e-7)
        and np.all(gain(row)[:, 2] >= -1e-7)
    ]

    def objective(row):
        h, w, m = gain(row).T
        u = h + 0.7 * m - 0.25 * w
        return (round(float(min(u)), 6), round(float(sum(u)), 6), -row["swaps"])

    first = max(eligible, key=objective)
    guarded, n_trials, n_eligible = calibrate_observability(sets, baseline, first)
    return dict(
        baseline=baseline.round(4).tolist(),
        validationContests=counts.astype(int).tolist(),
        firstPolicy=first,
        selected=guarded,
        observabilityTrials=n_trials,
        eligibleObservabilityPolicies=n_eligible,
        eligiblePolicies=len(eligible),
        testedPolicies=len(policies),
    )


def calibrate_observability(sets, baseline, first):
    """Require additional hits or covered metres without buying lower FP counts with unverified lines."""
    from itertools import product

    first_result = np.array(first["regionalScores"])
    old = first_result - baseline
    reference = np.maximum(1, baseline)
    regions = []
    for region in (0, 1):
        roofs = [(s, displaced, r) for group, s, displaced, r in sets if group == region]
        width = max(len(s) for s, _, _ in roofs)
        shape = (len(roofs), width)
        sig = np.zeros((*shape, 7))
        score = np.zeros((*shape, 3))
        padding = np.ones(shape, bool)
        for i, (s, displaced, r) in enumerate(roofs):
            n = len(s)
            sig[i, :n, :6] = s
            sig[i, :n, 6] = displaced
            score[i, :n] = r
            padding[i, :n] = False
        regions.append((sig, padding, score))
    policies = list(
        product(
            (0.0, 0.2, 0.5),
            (0.03, 0.10, 0.24),
            (0.0, 0.25, 0.75, 1.4),
            (0.0, 0.35, 0.9, 1.8),
            (0.0, 0.10, 0.30, 0.65),
            (0.0, 0.05, 0.14, 0.25),
        )
    )
    eligible = []
    for start in range(0, len(policies), 24):
        group = policies[start : start + 24]
        weights = np.array(
            [
                [1, -fp, metres, rank, conditional, comparable, -margin]
                for fp, metres, rank, conditional, comparable, margin in group
            ]
        ).T
        scores = []
        swaps = np.zeros(len(group), int)
        for sig, padding, score in regions:
            ranked = sig @ weights
            ranked[padding] = -np.inf
            winner = ranked.argmax(axis=1)
            ix = np.arange(len(sig))[:, None]
            swaps += sig[ix, winner, 6].sum(axis=0).astype(int)
            scores.append(score[ix, winner].sum(axis=0))
        for i, w in enumerate(group):
            table = np.array([s[i] for s in scores])
            gain = table - baseline
            # At identical capacity, extra uncredited predictions equal minus the gain in
            # true branches and confirmed errors (also includes unmatched measured troughs).
            if (
                np.all(table[:, 0] >= first_result[:, 0])
                and np.all(table[:, 2] >= first_result[:, 2] - 0.001)
                and np.all(gain[:, 1] <= 0)
                and np.all(-gain[:, 0] - gain[:, 1] <= 0.8 * (-old[:, 0] - old[:, 1]) + 1e-7)
            ):
                u = (table - first_result) / reference
                key = (
                    min(u[:, 0] + 0.7 * u[:, 2]),
                    sum(u[:, 0] + 0.7 * u[:, 2]),
                    -sum(abs(gain[:, 1]) / reference[:, 1]),
                )
                eligible.append(
                    (
                        key,
                        dict(
                            policy=list(w),
                            regionalScores=table.round(4).tolist(),
                            swaps=int(swaps[i]),
                        ),
                    )
                )
    if eligible:
        return max(eligible, key=lambda t: t[0])[1], len(policies), len(eligible)
    fp, metres, rank, margin = first["policy"]
    return {**first, "policy": [fp, metres, rank, 0, 0, margin]}, len(policies), 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "validation", "fit"))
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    if args.stage == "fit":
        train()
    else:
        WORK.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(args.workers) as pool:
            list(
                pool.map(
                    record,
                    batches("validation")
                    if args.stage == "validation"
                    else batches("train") + batches("validation"),
                )
            )
