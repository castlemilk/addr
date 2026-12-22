"""Learn crease roles from the topology model's own shared edges on separate development buildings."""

import argparse
import hashlib
import inspect
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import roof_crease_roles as model
from ..scene_training import atomic_json
from . import fit_supported_roof_joins as layout
from .fit_valley_edge_routes import agreement
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays
from .train_valley_branches import export

roster = layout.roster
OUT = layout.OUT / "roles"
WORK = layout.WORK / "roles"


def sources():
    parents = json.loads((layout.OUT / "training.json").read_bytes())
    # Select buildings without reading their marks, sizes or performance.
    train = sorted(
        parents["trainIds"], key=lambda u: hashlib.sha256(("crease-role-v1/" + u).encode()).digest()
    )[:700]
    return set(train), set(parents["validationIds"])


def batches():
    train, cal = sources()
    jobs = []
    for area in (*roster.TRAIN, "calibration"):
        keep = cal if area == "calibration" else train
        for _, t in roster.jobs(area):
            ids = sorted(set(roster.prior.data.base(area, t)) & keep)
            jobs.extend((area, t, i // 32, ids[i : i + 32]) for i in range(0, len(ids), 32))
    return jobs


def cache_paths(area, t, i):
    return WORK / f"{area}-{t}-{i}.npz", WORK / f"{area}-{t}-{i}.json.gz"


def feature_signature():
    # Calibration and publication can change while the raw supervision stays identical.
    code = (
        sources,
        batches,
        features,
        model.rows,
        model.indices,
        model.memberships,
        model.features,
        model.close_pairs,
        model.joined.rails,
        layout.development_roofs,
        agreement,
    )
    signature = hashlib.sha256("".join(inspect.getsource(f) for f in code).encode()).hexdigest()
    return [
        signature,
        *[
            model.DIGEST(p)
            for p in (
                model.joined.CARD,
                model.joined.__file__,
                model.measured.__file__,
                model.segment.__file__,
                layout.first.labels.__file__,
            )
        ],
    ]


def features(job):
    area, t, i, ids = job
    np_file, metadata = cache_paths(area, t, i)
    signature = feature_signature()
    if np_file.is_file() and metadata.is_file():
        doc = saved(metadata)
        if doc["source"] == signature and doc["arrays"] == model.DIGEST(np_file):
            return
    xx = []
    rows = []
    bases = roster.prior.data.base(area, t)
    height, cell, ties = roster.surface(area, t)
    for uid, im, roof, g, shift, tri in layout.development_roofs(area, t, set(ids)):
        old = bases[uid]
        if old["input"] != layout.first.old.run.batch.fingerprint(im, roof, g):
            raise ValueError(f"Photograph or footprint changed for {uid}")
        truth = layout.first.labels.swiss_lines(tri, g, shift)
        field = model.joined.plane.field_model.infer(im, roof, g)
        tie = roster.prior.grid_origin(ties[uid], roof, g, cell)
        for surface in (None, (height, tie, cell)):
            parent = (
                model.joined.aerial.compute(im, roof, g, old["base"], old["candidates"])
                if surface is None
                else model.measured.predict(
                    old["base"], roof, g, height, tie, cell, old["candidates"]
                )
            )
            planes = model.joined.plane.predict(im, roof, g, surface=surface, field=field)
            graph = model.joined.choose(im, roof, g, parent, planes, field)
            items = model.rows(graph)
            x = model.features(roof, g, field, surface, graph)
            if len(x):
                xx.append(x)
            p = np.array([q["points"] for q in items]).reshape(-1, 2, 2) * g
            ref = [np.asarray(truth[k]).reshape(-1, 2, 2) * g for k in model.KINDS]
            bands = [agreement(refs, p) for refs in ref]
            rows.append(
                dict(
                    id=uid,
                    measured=surface is not None,
                    original=model.indices(items).tolist(),
                    closePairs=model.close_pairs(items, g),
                    length=[np.linalg.norm(v[:, 1] - v[:, 0], axis=1).tolist() for v in ref],
                    match=[np.round(v, 5).tolist() for v in bands],
                )
            )
    if set(r["id"] for r in rows) != set(ids) or len(rows) != 2 * len(ids):
        raise ValueError("Missing development roof")
    arr = np.concatenate(xx) if xx else np.empty((0, 0), np.float32)
    sha = save_arrays(np_file, x=arr)
    compressed(metadata, dict(source=signature, arrays=sha, rows=rows))
    print("Labelled shared edges", area, t, i, len(ids), len(arr), flush=True)


def material():
    xs, ys, ws = [], [], []
    valid = []
    for area, t, i, ids in batches():
        np_file, metadata = cache_paths(area, t, i)
        doc = saved(metadata)
        if {r["id"] for r in doc["rows"]} != set(ids):
            raise ValueError("Building roster differs")
        if doc["source"] != feature_signature() or model.DIGEST(np_file) != doc["arrays"]:
            raise ValueError("Different crease training inputs")
        with np.load(np_file, allow_pickle=False) as d:
            x = d["x"]
        offset = 0
        for r in doc["rows"]:
            roles = np.asarray(r["original"], int)
            n = len(roles)
            feats = x[offset : offset + n]
            offset += n
            bands = [
                np.asarray(v).reshape(len(le), n)
                for v, le in zip(r["match"], r["length"], strict=True)
            ]
            if area == "calibration":
                valid.append((r["measured"], roles, feats, bands, r["length"], r["closePairs"]))
            elif n:
                xs.append(feats)
                ys.append(np.stack([a.max(0, initial=0) >= 0.5 for a in bands], axis=1))
                ws.extend([1 / np.sqrt(max(1, n))] * n)
        if offset != len(x):
            raise ValueError("Mismatched per-roof edge features")
    return np.concatenate(xs), np.concatenate(ys), np.asarray(ws), valid


def score_roles(roles, bands, lengths):
    result = []
    for k, (a, lens) in enumerate(zip(bands, lengths, strict=True)):
        a = a[:, roles == k]
        valid = a >= 0.5
        first, second = linear_sum_assignment(a + valid * (max(a.shape) + 1), maximize=True)
        scores = a[first, second]
        yes = scores >= 0.5
        good = np.sum(yes)
        # Exact typed hits and near-complete spans; length is a training proxy.
        result.append(
            [good, a.shape[1] - good, np.sum(scores >= 0.9), sum(scores * np.asarray(lens)[first])]
        )
    return np.array(result)


def assess(policy, group, cache):
    total = np.zeros((3, 4))
    for seen, (roles, proba, eligible, bands, lengths, pairs) in zip(cache, group, strict=True):
        chosen = model.decisions(roles, proba, policy, eligible, pairs)
        key = chosen.tobytes()
        if key not in seen:
            seen[key] = score_roles(chosen, bands, lengths)
        total += seen[key]
    return total


def calibrate(rows, heads):
    by_mode = {False: [], True: []}
    for measured, roles, x, bands, lengths, pairs in rows:
        proba = model.probabilities(x, heads)
        by_mode[measured].append((roles, proba, model.eligible(x), bands, lengths, pairs))
    unchanged = dict(add=2.0, replace=0.0, withdraw=0.0, margin=0.0)
    # Positive prevalence and reliability differ for a ridge, hip and valley.
    # A weak hip should not receive the abstention cutoff of a well-supported ridge.
    settings = (
        [unchanged]
        + [
            {**unchanged, "withdraw": w}
            for w in (0.003, 0.008, 0.015, 0.03, 0.06, 0.10, 0.16, 0.24)
        ]
        + [
            dict(add=a, withdraw=w, replace=w, margin=0.20)
            for a in (0.38, 0.57, 0.76)
            for w in (0.0, 0.015, 0.06, 0.16)
        ]
    )
    rules, summary = {}, {}
    for mode, group in by_mode.items():
        cache = [{} for _ in group]

        selected = {k: unchanged for k in model.KINDS}
        baseline = assess({"byKind": selected}, group, cache)
        best, after = 0.0, baseline
        for _ in range(2):
            previous = best
            for kind in model.KINDS:
                options = dict(selected)
                for candidate in settings:
                    options[kind] = candidate
                    total = assess({"byKind": options}, group, cache)
                    diff = total - baseline
                    if (diff[:, 0] < 0).any() or (diff[:, 2] < 0).any() or (diff[:, 1] > 0).any():
                        continue
                    q = float(
                        (diff[:, 0] * [1, 0.8, 1.4]).sum()
                        + 0.6 * diff[:, 2].sum()
                        - 0.55 * diff[:, 1].sum()
                        + 0.015 * diff[:, 3].sum()
                    )
                    if q > best:
                        selected[kind], best, after = candidate, q, total
            if best == previous:
                break
        name = "measured" if mode else "aerial"
        rules[name] = {"byKind": selected}
        summary[name] = dict(
            buildings=len(group), before=baseline.tolist(), after=after.tolist(), policy=rules[name]
        )
    return rules, summary


def fit():
    x, y, w, validation = material()
    weights = {}
    heads = []
    for k, kind in enumerate(model.KINDS):
        clf = HistGradientBoostingClassifier(
            max_iter=125,
            max_leaf_nodes=15,
            max_depth=5,
            min_samples_leaf=20,
            l2_regularization=6,
            learning_rate=0.07,
            early_stopping=False,
            random_state=38200 + k,
        )
        with threadpool_limits(limits=3):
            clf.fit(x, y[:, k], sample_weight=w / w.mean())
            head = export(clf)
            pred = clf.predict_proba(x[::83])[:, 1]
        if not np.allclose(model.joined.plane.rank.probabilities(x[::83], head), pred, atol=1e-6):
            raise ValueError("Portable classifier differs from fitted weights")
        heads.append(head)
        weights.update({kind + "_" + name: v for name, v in head.items()})
    rules, cal = calibrate(validation, heads)
    train, valid = sources()
    hold = {
        q["id"] for block in roster.saved(layout.OUT / "footprints.json.gz").values() for q in block
    }
    if train & valid or (train | valid) & hold:
        raise ValueError("Held-out buildings leaked into training")
    save_arrays(model.WEIGHTS, **weights)
    atomic_json(model.CARD, dict(version=model.VERSION, sha256=model.identity(), policy=rules))
    atomic_json(
        OUT / "training.json",
        dict(
            trainingIds=sorted(train),
            validationIds=sorted(valid),
            sampledBoundaries=len(x),
            acceptedExamples=dict(zip(model.KINDS, y.sum(0).tolist(), strict=True)),
            calibration=cal,
            referenceColumns=["matched", "false", "full", "length proxy"],
            trainer=model.DIGEST(__file__),
        ),
    )
    print("Trained crease roles", len(train), len(x), len(valid), rules, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "fit"))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    if args.stage == "fit":
        fit()
    else:
        with ProcessPoolExecutor(
            args.workers, initializer=layout.first.old.run.train.dev.init
        ) as pool:
            list(pool.map(features, batches()))
