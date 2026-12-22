"""Fit the crest, summit and valley heads on the 87 separate survey repair roofs."""

import argparse
import hashlib
import inspect
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .. import roof_crest_repair as model
from ..scene_training import atomic_json
from . import crest_repair_roster as roster
from . import fit_roof_joint_topology as last
from .fit_valley_edge_routes import agreement, tube_fraction
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays
from .train_valley_branches import export

OUT, WORK, prior = roster.OUT, roster.WORK, roster.previous


def ids():
    train = {r["roof"] for r in saved(prior.OUT / "training-repairs.json.gz")}
    previous = json.loads((prior.OUT / "training.json").read_bytes())
    val = set(previous["validationIds"])
    test = {r["id"] for r in saved(prior.OUT / "drawings.json.gz")}
    fresh = {r["id"] for tile in saved(OUT / "footprints.json.gz").values() for r in tile}
    if (
        len(train) != 87
        or not train <= set(previous["trainingIds"])
        or train & val
        or (train | val) & (test | fresh)
        or test & fresh
    ):
        raise ValueError("Training, calibration and test roofs must be physically separate")
    return train, val


def jobs():
    train, val = ids()
    return [
        (j, sorted((val if j[0] == "calibration" else train) & set(j[3])))
        for j in last.data.fit.batches()
        if (val if j[0] == "calibration" else train) & set(j[3])
    ]


def graph_inputs(job):
    return model.DIGEST(last.data.cache_path(job)), model.DIGEST(last.last.initial.batch_file(job))


def base_graph(r, src, im, roof, g, field):
    cut, heads = model.parent.parent.parent.registered()
    opt = src["options"]
    probs = model.parent.parent.parent.probabilities(np.asarray(src["x"][: len(opt)]), heads)
    current = model.parent.parent.parent.apply(
        r["graph"],
        opt,
        probs,
        model.parent.parent.parent.select(opt, probs, cut["rules"], r["graph"], g),
        g,
    )
    early = model.parent.parent.complete(im, roof, g, field, current, r["previous"])
    baseline = model.parent.complete(im, roof, g, field, early, r["previous"])
    return baseline, early


def supervision(graph, ref, g):
    qs = []
    distances = []
    y = []
    order = [q["kind"] for q in graph["lines"]] + ["apex"] * len(graph["apexes"])
    labels = np.zeros(len(order))
    for name in model.KINDS:
        ix = np.flatnonzero(np.array(order) == name) if len(order) else np.array([], dtype=int)
        a = np.asarray(ref[name])
        b = model.points(graph, name)
        if name == "apex":
            dist = np.linalg.norm(a.reshape(-1, 1, 2) - b.reshape(1, -1, 2), axis=2) * g
            q = np.where(dist <= 0.5, 1 - 0.35 * dist / 0.5, 0)
            cover = (dist <= 0.5).astype(float)
            length = np.ones(len(a))
        else:
            a = a.reshape(-1, 2, 2) * g
            b = b * g
            q = agreement(a, b)
            length = np.linalg.norm(a[:, 1] - a[:, 0], axis=1)
            dx = a[:, 1] - a[:, 0]
            dy = b[:, 1] - b[:, 0]
            cos = np.abs(dx @ dy.T) / np.maximum(1e-8, length[:, None] * np.linalg.norm(dy, axis=1))
            cover = tube_fraction(a, b) * (cos >= 0.97)
        labels[ix] = 0.90 * (q.max(axis=0, initial=0) >= 0.5) + 0.10 * cover.max(axis=0, initial=0)
        qs.append(q.round(4).tolist())
        distances.append(cover.round(4).tolist())
        y.append(length.round(4).tolist())
    return labels, qs, distances, y


def cache(job):
    a, t, i, _ = job
    return WORK / f"features-{a}-{t}-{i}.json.gz"


def sig(job):
    code = (
        supervision,
        prepare,
        base_graph,
        model.candidates,
        model.descriptors,
        model.restore,
        model.aligned,
        model.points,
        model.layout_agreement,
    )
    return [
        hashlib.sha256("".join(inspect.getsource(f) for f in code).encode()).hexdigest(),
        model.DIGEST(model.wings.__file__),
        model.DIGEST(model.parent.CARD),
        prior.first.old.run.batch.fingerprint.__name__,
        *graph_inputs(job),
    ]


def prepare(arg):
    job, subset = arg
    signature = sig(job)
    path = cache(job)
    if path.exists() and saved(path)["signature"] == signature:
        return
    old = {r["id"]: r for r in saved(last.data.cache_path(job))["rows"]}
    src = {r["id"]: r for r in saved(last.last.initial.batch_file(job))["rows"]}
    rows = []
    for uid, im, roof, g, shift, tri in last.data.fit.layout.development_roofs(
        job[0], job[1], set(subset)
    ):
        r = old[uid]
        if prior.first.old.run.batch.fingerprint(im, roof, g) != r["input"]:
            raise ValueError("Development source changed")
        field = model.parent.plane.field_model.infer(im, roof, g)
        base, earlier = base_graph(r, src[uid], im, roof, g, field)
        opts = model.candidates(im, roof, g, field, base, earlier)
        ref = prior.first.fit.labels.swiss_lines(tri, g, shift)
        grid = prior.first.first.reference_grid(im, roof, g, shift, tri)
        cfg = []
        for name, graph, x, kinds in opts:
            y, m, c, lengths = supervision(graph, ref, g)
            faces = prior.first.first.face_score(grid, prior.first.first.ref_faces(graph), g)
            item = dict(
                name=name,
                x=x.round(6).tolist(),
                t=kinds.tolist(),
                y=y.tolist(),
                graph={k: graph[k] for k in ("lines", "apexes")},
                q=m,
                coverage=c,
                markedLengths=lengths,
                faces=[faces["matched"], faces["drawn"], faces["marked"]],
            )
            cfg.append(item)
        rows.append(dict(id=uid, g=g, options=cfg))
    if set(subset) != {r["id"] for r in rows}:
        raise ValueError("Missing development roof")
    compressed(path, dict(signature=signature, rows=rows))
    print(job[:3], len(rows), sum(len(r["options"]) for r in rows), flush=True)


def measurements(item, keep):
    kinds = np.array(item["t"])
    result = []
    for k in range(4):
        length = np.array(item["markedLengths"][k])
        use = keep[kinds == k]
        n, use_n = len(length), int(use.sum())
        if len(use) and n:
            q = np.asarray(item["q"][k])[:, use]
            cover = np.asarray(item["coverage"][k])[:, use]
            ii, jj = linear_sum_assignment(q + (q >= 0.5) * (max(q.shape) + 1), maximize=True)
            matched = int(np.sum(q[ii, jj] >= 0.5))
            covered = length @ cover.max(axis=1, initial=0)
        else:
            matched, covered = 0, 0.0
        result.append([matched, use_n, n, covered, length.sum()])
    h, d, m = item["faces"]
    result.append([h, d, m, h, m])
    return np.asarray(result)


def hits(item, used):
    n = len(item["markedLengths"][2])
    matrix = np.asarray(item["q"][2]).reshape(n, int(np.sum(np.array(item["t"]) == 2)))[:, used]
    mask = np.zeros(n, bool)
    if matrix.size:
        i, j = linear_sum_assignment(
            matrix + (matrix >= 0.5) * (max(matrix.shape) + 1), maximize=True
        )
        mask[i] = matrix[i, j] >= 0.5
    return mask


def fit():
    train, val = ids()
    groups = {k: [] for k in ("fit", "calibration")}
    for job, _ in jobs():
        data = saved(cache(job))
        if data["signature"] != sig(job):
            raise ValueError("Stale developmental examples")
        groups["calibration" if job[0] == "calibration" else "fit"] += data["rows"]
    if {r["id"] for r in groups["fit"]} != train or {r["id"] for r in groups["calibration"]} != val:
        raise ValueError("The repair roster has not been fitted in full")
    xx = []
    yy = []
    tt = []
    weights = []
    masked_rows = 0
    for r in groups["fit"]:
        opts = [t for t in r["options"] if t["t"]]
        for t in opts:
            xx += t["x"]
            yy += t["y"]
            tt += t["t"]
            importance = 1 / max(1, len(opts)) ** 0.5 / max(1, len(t["t"])) ** 0.35
            weights.extend([importance] * len(t["t"]))
            if t["name"] in ("previous", "earlier", "valley-repair"):
                continue
            mx = np.array(t["x"])
            if not mx[:, [5, 6, 8, 9, 10, 12]].any():
                continue
            # Erase both prior models' crest evidence on an otherwise identical
            # wing. Reuse its survey targets to learn the faces-without-crests case.
            mx[:, [5, 6, 8, 9, 10, 12]] = 0
            apex = np.array(t["t"]) == 3
            mx[np.ix_(~apex, [60, 61, 63, 64])] = 0.0
            mx[np.ix_(apex, [60, 61])] = 50 * r["g"]
            xx.extend(mx.tolist())
            yy.extend(t["y"])
            tt.extend(t["t"])
            weights.extend([importance * 0.65] * len(t["t"]))
            masked_rows += len(t["t"])
    x = np.asarray(xx)
    y = np.array(yy)
    typ = np.array(tt)
    w = np.array(weights)
    heads = []
    arrays = {}
    counts = {}
    for k, name in enumerate(model.KINDS):
        use = typ == k
        h = HistGradientBoostingRegressor(
            max_iter=110,
            max_leaf_nodes=12,
            max_depth=4,
            l2_regularization=8,
            min_samples_leaf=17,
            learning_rate=0.065,
            early_stopping=False,
            random_state=4104 + k,
        )
        with threadpool_limits(limits=2):
            h.fit(x[use], y[use], sample_weight=w[use] / w[use].mean())
            head = export(h)
            assert np.allclose(
                h.predict(x[use][::47]),
                model.parent.plane.rank.tree_scores(x[use][::47], head),
                atol=1e-6,
            )
        heads.append(head)
        arrays.update({name + "_" + n: v for n, v in head.items()})
        counts[name] = [int(use.sum()), int((y[use] >= 0.85).sum())]
    # Score each photograph once per operating point. Tuning sees only the
    # physically separate calibration roofs and the existing v40 comparator.
    calibration = []
    for r in groups["calibration"]:
        opts = r["options"]
        ps = [model.probabilities(q["x"], np.array(q["t"]), heads) for q in opts]
        calibration.append((r, opts, ps))
    base = np.sum([measurements(o[0], np.ones(len(p[0]), bool)) for _, o, p in calibration], axis=0)

    def metrics(m):
        return 0.75 * 2 * m[:, 0] / np.maximum(1, m[:, 1] + m[:, 2]) + 0.25 * m[:, 3] / np.maximum(
            1, m[:, 4]
        )

    starved = [
        i
        for i, (_, o, _) in enumerate(calibration)
        if not any(q["kind"] in ("ridge", "hip") for q in o[0]["graph"]["lines"])
        and o[0]["faces"][1] >= 3
    ]
    starved_base = sum(
        measurements(calibration[i][1][0], np.ones(len(calibration[i][2][0]), bool))
        for i in starved
    )
    trials = []
    lost_total = 0
    cal_rows = []
    for r, opts, probs in calibration:
        records = [(q["name"], q["graph"], q["x"], np.array(q["t"], int)) for q in opts]
        earlier = model.earlier_valleys(records, r["g"])
        source = next((q for q in opts if q["name"] == "earlier"), None)

        lost = (
            (hits(source, slice(None)) & ~hits(opts[0], slice(None)))
            if source
            else np.zeros(len(opts[0]["markedLengths"][2]), bool)
        )
        lost_total += int(lost.sum())
        cal_rows.append((r, opts, probs, records, earlier, lost))
    masks = [
        np.array([model.eligible_layout(o["name"], opts[0]["graph"]) for o in opts])
        for _, opts, _ in calibration
    ]
    for threshold, strength in product(
        ([0.11, 0.17, 0.15, 0.14], [0.17, 0.24, 0.17, 0.19], [0.23, 0.30, 0.20, 0.23]),
        (0.0, 0.32, 0.62),
    ):
        matrix, stats, losses, saved_prior, matched_prior = [], [], [], [], []
        for r, opts, ps, records, earlier, lost in cal_rows:
            qs, ms, penalty, retention, recovered = [], [], [], [], []
            base_lines = opts[0]["graph"]["lines"]
            for item, record, probability in zip(opts, records, ps, strict=True):
                name, graph, x, t = record
                p = model.supported_scores(name, graph, x, t, probability, records[0][1], strength)
                keep = model.decisions(name, t, p, graph, threshold, r["g"])
                qs.append(
                    [[p[(t == k) & keep].sum(), (1 - p[(t == k) & keep]).sum()] for k in range(4)]
                )
                ms.append(measurements(item, keep))
                out = np.array(
                    [
                        q["points"]
                        for i, q in enumerate(graph["lines"])
                        if keep[i] and q["kind"] == "valley"
                    ]
                ).reshape(-1, 2, 2)
                penalty.append(
                    sum(
                        ps[0][i]
                        for i, q in enumerate(base_lines)
                        if q["kind"] == "valley"
                        and model.aligned(np.asarray(q["points"]), out, r["g"]) < 0.55
                    )
                    if name not in ("previous", "earlier", "valley-repair")
                    else 0.0
                )
                retention.append(model.retention(earlier, graph, keep, r["g"]))
                recovered.append(int((lost & hits(item, keep[t == 2])).sum()))
                if (
                    name != "previous"
                    and len(model.points(records[0][1], "ridge"))
                    and not len(model.points(graph, "ridge"))
                ):
                    qs[-1][0][0] -= 0.5
            matrix.append(np.asarray(qs))
            stats.append(np.asarray(ms))
            losses.append(np.array(penalty))
            saved_prior.append(np.array(retention))
            matched_prior.append(np.array(recovered))
        for cost, weights, loss, margin, restore, protect in product(
            (0.15, 0.32),
            ([1.4, 0.38, 1.3, 1.15], [1.25, 0.55, 2.6, 1.3]),
            (0.55, 1.7),
            (0.12, 0.65),
            (0.0, 0.75, 2.0, 5.0),
            (False, True),
        ):
            rule = dict(
                thresholds=threshold,
                extraCost=[cost, cost * 1.5, cost, cost],
                weights=weights,
                valleyLoss=loss,
                margin=margin,
                wingSupport=strength,
                retention=restore,
                protectEstablished=protect,
            )
            picks = []
            for q, pen, prev, allowed in zip(matrix, losses, saved_prior, masks, strict=True):
                scores = (
                    (q[:, :, 0] - q[:, :, 1] * rule["extraCost"]) @ weights
                    - pen * loss
                    + prev * restore
                )
                scores[1:] -= margin
                if protect:
                    scores[~allowed] = -np.inf
                picks.append(int(np.argmax(scores)))
            after = sum(m[i] for m, i in zip(stats, picks, strict=True))
            recovered = sum(int(v[i]) for v, i in zip(matched_prior, picks, strict=True))
            delta = metrics(after) - metrics(base)
            # Fit operating points for the explicit prior-valley regression and
            # for the complete roster. A false added valley still costs on that roster.
            starved_after = sum(stats[i][picks[i]] for i in starved)
            subgroup = metrics(starved_after) - metrics(starved_base) if starved else np.zeros(5)
            value = float(
                delta @ [0.29, 0.08, 0.29, 0.26, 0.08]
                + 0.17 * min(delta[:4])
                + 0.035 * recovered / max(1, lost_total)
                + 0.20 * subgroup @ [0.40, 0, 0.15, 0.45, 0]
            )
            trials.append(
                dict(
                    policy=rule,
                    value=value,
                    delta=delta.tolist(),
                    after=after.tolist(),
                    changes=sum(i > 0 for i in picks),
                    restored=recovered,
                )
            )
    active = [t for t in trials if t["changes"]]
    eligible = [t for t in active if all(t["after"][k][0] >= base[k, 0] for k in (0, 2, 3))]
    balanced = [
        t
        for t in eligible
        if all(t["after"][k][0] >= 0.98 * base[k, 0] for k in (1, 4))
        and t["after"][0][1] - t["after"][0][0] <= 1.10 * (base[0, 1] - base[0, 0])
    ]
    best = max(balanced or eligible or active or trials, key=lambda t: t["value"])
    save_arrays(model.WEIGHTS, **arrays)
    atomic_json(
        model.CARD, dict(version=model.VERSION, policy=best["policy"], sha256=model.identity())
    )
    atomic_json(
        OUT / "training.json",
        dict(
            trainingIds=sorted(train),
            validationIds=sorted(val),
            examples=counts,
            simulatedMissingCrestExamples=masked_rows,
            layouts=sum(len(r["options"]) for r in groups["fit"]),
            base=base.tolist(),
            best=best,
            operatingPoints=len(trials),
            calibrationLostValleys=lost_total,
            calibrationRoofsWithFacesButNoCrests=len(starved),
            bestByWingSupport=[
                max(
                    (t for t in eligible or trials if t["policy"]["wingSupport"] == w),
                    key=lambda t: t["value"],
                    default=None,
                )
                for w in (0.0, 0.32, 0.62)
            ],
            trainer=model.DIGEST(__file__),
            repairRoster=model.DIGEST(prior.OUT / "training-repairs.json.gz"),
        ),
    )
    print("Fitted", counts, "chosen", best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit"))
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if args.stage == "fit":
        fit()
    else:
        with ProcessPoolExecutor(
            args.workers, initializer=prior.first.old.run.train.dev.init
        ) as pool:
            list(pool.map(prepare, jobs()))
