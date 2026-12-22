"""Fit reciprocal ridge agreement on adjoining fitting roofs, then choose a validation operating point."""

import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .. import reciprocal_crest as selector
from . import calibrate_joined_gables as calibration
from . import learn_joined_gables as fit
from . import reciprocal_crest_roofs as data

base = selector.base
old, cases, OUT, WORK = data.old, data.cases, data.OUT, data.WORK


def unpack(job):
    r, near, far = job
    result = selector.proposals(near, far)
    return (r, result)


def collect(name):
    rows, ds = fit.packed(name)
    if len(rows) % 2:
        raise ValueError("Missing opposite direction")
    at = 0
    jobs = []
    forms = {}
    if name == "train":
        from . import learn_gable_roof_form as form

        with ProcessPoolExecutor(5) as pool:
            flats = list(pool.map(form.one, data.earlier.records("train"), chunksize=4))
    else:
        flats = old.read(data.earlier.WORK / (name + "-forms.json"))
    for p in flats:
        forms[tuple(sorted([p["source"], p["peer"]]))] = p["dual"]
    spans = []
    for r in rows:
        n = r["n"]
        k = tuple(sorted([r["source"], r["peer"]]))
        spans.append(
            base.Pool(
                ds["paths"][at : at + n],
                ds["x"][at : at + n],
                ds["prior"][at : at + n],
                0,
                forms[k],
            )
            if n
            else None
        )
        at += n
    for i in range(0, len(rows), 2):
        a, b = rows[i : i + 2]
        if a["source"] != b["peer"] or b["source"] != a["peer"]:
            raise ValueError("Both candidates need the same native image window")
        jobs.extend([(a, spans[i], spans[i + 1]), (b, spans[i + 1], spans[i])])
    with ProcessPoolExecutor(5) as pool:
        packed = list(pool.map(unpack, jobs, chunksize=2))
    with (WORK / (name + ".pkl")).open("wb") as f:
        pickle.dump(packed, f, protocol=5)
    print(
        name,
        len(rows) // 2,
        "pairs",
        sum(len(p.paths) for r, p in packed if p),
        "paths",
        flush=True,
    )


def labels(pool, r):
    x = pool.paths
    y = np.zeros((len(x), 3))
    length = np.linalg.norm(x[:, 1, 1] - x[:, 1, 0], axis=1)
    unsupported = length.copy()
    for a, b in zip(r["sourceTruth"], r["truth"], strict=True):
        a, b = np.asarray(a), np.asarray(b)
        near = fit.side_scores(x[:, 0], a)
        far = fit.side_scores(x[:, 1], b)
        match = near[:, 0] * far[:, 0]
        # Penalise metres lacking support even when a short subsegment qualifies as a match.
        v = b[1] - b[0]
        u = base.geo.unit(v)
        n = base.geo.normal(u)
        points = x[:, 1]
        along = (points - b[0]) @ u
        lateral = (points - b[0]) @ n
        lo = np.zeros(len(x))
        hi = np.ones(len(x))
        possible = (points[:, 1] - points[:, 0]) @ u / length > np.cos(np.deg2rad(10))
        for col, left, right in ((along, 0, np.linalg.norm(v)), (lateral, -0.5, 0.5)):
            delta = col[:, 1] - col[:, 0]
            parallel = abs(delta) < 1e-6
            possible &= ~parallel | ((col[:, 0] >= left) & (col[:, 0] <= right))
            div = np.where(parallel, 1.0, delta)
            start = (left - col[:, 0]) / div
            end = (right - col[:, 0]) / div
            lo = np.maximum(lo, np.where(parallel, 0, np.minimum(start, end)))
            hi = np.minimum(hi, np.where(parallel, 1, np.maximum(start, end)))
        supported = (hi - lo).clip(0, 1) * length * possible
        target = (
            0.28 * match
            + 0.30 * (supported / np.linalg.norm(v)).clip(0, 1)
            + 0.19 * supported / length
            + 0.18 * near[:, 2]
            + 0.05 * far[:, 4]
        )
        y[:, 0] = np.maximum(y[:, 0], match)
        y[:, 1] = np.maximum(y[:, 1], target)
        unsupported = np.minimum(unsupported, length - supported)
    y[:, 2] = (unsupported / 10).clip(0, 1.5)
    return y


def load_rows(name):
    with (WORK / (name + ".pkl")).open("rb") as f:
        return pickle.load(f)


def fit_heads():
    x = []
    y = []
    weight = []
    rng = np.random.default_rng(837533)
    for r, p in load_rows("train"):
        if p is None:
            continue
        yy = labels(p, r)
        ids = set(np.flatnonzero(p.incumbent).tolist())
        for mode, count in (
            (yy[:, 0] > 0.5, 32),
            ((yy[:, 0] < 0.5) & (yy[:, 1] > 0.25), 32),
            (yy[:, 1] <= 0.25, 36),
        ):
            group = np.flatnonzero(mode)
            ids.update(rng.choice(group, min(count, len(group)), replace=False).tolist())
        ids = sorted(ids)
        x.append(p.x[ids])
        y.append(yy[ids])
        weight.extend([1 / np.sqrt(len(ids))] * len(ids))
    x = np.concatenate(x)
    y = np.concatenate(y)
    w = np.array(weight)
    w /= w.mean()
    weights = {}
    for k, name in enumerate(("match", "utility", "excess")):
        cls = HistGradientBoostingClassifier if k == 0 else HistGradientBoostingRegressor
        tree = cls(
            max_iter=120,
            learning_rate=0.058,
            max_leaf_nodes=12,
            max_depth=4,
            min_samples_leaf=20,
            l2_regularization=4,
            random_state=4242,
            early_stopping=False,
        )
        tree.fit(x, y[:, k], sample_weight=w)
        h = fit.old_fit.fit.previous.prior.trees.export(tree)
        check = (
            base.geo.base.core.prob(h, x[::13])
            if k == 0
            else base.geo.base.core.parent.endpoint_score(h, x[::13])
        )
        expected = tree.predict_proba(x[::13])[:, 1] if k == 0 else tree.predict(x[::13])
        if not np.allclose(expected, check, atol=1e-7):
            raise ValueError("Changed reciprocal weights")
        p = OUT / (name + ".npz")
        np.savez_compressed(p, **h)
        weights[name] = data.earlier.sha(p)
    old.corpus.save(
        OUT / "weights.json", dict(files=weights, sampledPaths=len(x), pairs=205, seed=4242)
    )
    print(len(x), "measured reciprocal path choices", flush=True)


def control_cases():
    out = []
    for chimney in (True, False):
        folder = base.geo.base.OUT if chimney else base.geo.OUT
        item = old.read(
            folder / ("chimney-blind-input.json" if chimney else "height-step-input.json")
        )
        shell = cases.prior.footprint(item["eave"])
        g = item["metresPerPixel"]
        ref = (
            np.asarray(old.read(folder / "chimney-check.json")["farSide"][0]["mark"]) * g
            if chimney
            else None
        )
        with Image.open(
            folder / ("chimney-native.png" if chimney else "height-step-original.png")
        ) as im:
            initial = (
                base.geo.base.trace(im, shell, g, item["lines"])[0]
                if chimney
                else item["independentSourceRidges"]
            )
            for z in item["adjoiningRoofs"]:
                f = base.enumerate_paths(im, shell, g, initial, z)
                b = base.enumerate_paths(
                    im,
                    cases.prior.footprint(z["eave"]),
                    g,
                    z.get("independentRidges", []),
                    dict(id="source", eave=item["eave"], independentRidges=initial),
                )
                p = selector.proposals(f, b)
                out.append((p, selector.rates(p) if p is not None else None, ref))
    return out


def calibrate():
    rows = []
    base_sum = np.zeros(5)
    checks = control_cases()
    for name in ("dev", "prior-dev"):
        for r, p in load_rows(name):
            base_sum += calibration.summarize(r, p.paths[p.incumbent] if p is not None else [])
            rows.append((r, p, selector.rates(p) if p is not None else None, {}))
    tests = []
    for gate, cost, margin, extension, flat_penalty in product(
        (0.28, 0.40, 0.50, 0.60, 0.70, 0.80, 0.88, 0.95),
        (0.18, 0.52, 0.95),
        (0.04, 0.13, 0.24, 0.45),
        (0.35, 1.5, 4.0),
        (0.55, 1.25),
    ):
        policy = dict(
            gate=gate,
            cost=cost,
            margin=margin,
            extension=extension,
            replace=0.35,
            minimum=0.18,
            flatPenalty=flat_penalty,
        )
        passed = True
        for p, score, ref in checks:
            inds = selector.select(p, score, policy) if p is not None else []
            if (ref is None and inds) or (
                ref is not None
                and (
                    len(inds) != 1
                    or np.linalg.norm(p.paths[inds[0][0], 1] - ref, axis=1).max() >= 0.5
                )
            ):
                passed = False
                break
        if not passed:
            continue
        total = np.zeros(5)
        for r, p, score, cache in rows:
            ids = (
                tuple(sorted(j for j, anchor in selector.select(p, score, policy)))
                if p is not None
                else ()
            )
            if ids not in cache:
                cache[ids] = calibration.summarize(r, p.paths[list(ids)] if ids else [])
            total += cache[ids]
        tests.append((total, policy))
    feasible = [
        q
        for q in tests
        if q[0][0] < base_sum[0]
        and q[0][1] <= base_sum[1]
        and q[0][2] > base_sum[2]
        and q[0][3] < base_sum[3]
    ]

    def value(q):
        m = q[0]
        return -2.0 * m[0] - 2.3 * m[1] + 0.055 * m[2] - 0.14 * m[3] + 0.6 * m[4]

    m, p = max(feasible or tests, key=value)
    card = dict(
        policy=p,
        validationPairs=len(rows) // 2,
        feasible=bool(feasible),
        before=base_sum.tolist(),
        after=m.tolist(),
        weights=data.earlier.sha(OUT / "weights.json"),
    )
    old.corpus.save(OUT / "operating-point.json", card)
    print(card, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("train", "dev", "prior-dev", "fit", "calibrate"))
    stage = p.parse_args().stage
    if stage == "fit":
        fit_heads()
    elif stage == "calibrate":
        calibrate()
    else:
        collect(stage)
