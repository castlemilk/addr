"""Fit fold support and select its release thresholds on geographically separate roofs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from shapely import affinity
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .. import roof_junction_completion as model
from ..scene_training import atomic_json
from . import fit_simple_valleys as fit
from . import roof_junction_roster as roster
from .calibrate_measured_seams import shifted
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays
from .train_valley_branches import export, matching

OUT, WORK = roster.OUT, roster.WORK
MODES = ("aerial", "measured")


def relocate(graph, offset):
    return {
        **shifted(graph, offset),
        "apexes": [
            {**a, "point": (np.asarray(a["point"]) - offset).tolist()} for a in graph["apexes"]
        ],
    }


def paired(marked, kinds, points, g):
    valid = []
    for k, t in zip(model.KINDS, marked, strict=True):
        okay = matching(np.array(t) * g, points * g)
        valid.extend(okay & (kinds == k))
    return (
        np.asarray(valid, dtype=bool).reshape(-1, len(kinds))
        if len(kinds)
        else np.zeros((sum(map(len, marked)), 0), bool)
    )


def assignment(valid):
    if not valid.size:
        return 0
    return int(np.sum(maximum_bipartite_matching(csr_matrix(valid), perm_type="column") >= 0))


def packet(candidate, baseline, ref, g):
    d = model.describe(candidate, baseline, g)
    graph = candidate[2]
    marked = [np.asarray(ref[k]).reshape(-1, 2, 2) for k in model.KINDS]
    p = np.array([q["points"] for q in graph["lines"]])
    kinds = np.array([q["kind"] for q in graph["lines"]])
    native = [q for q in baseline["lines"] if q["kind"] in model.KINDS]
    bp = np.array([q["points"] for q in native]).reshape(-1, 2, 2)
    ba = assignment(paired(marked, np.array([q["kind"] for q in native]), bp, g))
    okay = paired(marked, kinds, p, g)
    station = np.linspace(0.025, 0.975, 24)
    xy = p[:, :1] + np.diff(p, axis=1) * station[None, :, None]
    u = p[:, 1] - p[:, 0]
    u /= np.linalg.norm(u, axis=1)[:, None]
    truth = np.zeros(len(p))
    for k, marks in zip(model.KINDS, marked, strict=True):
        which = kinds == k
        if which.any():
            aligned = fit.labels(
                xy[which].reshape(-1, 2), np.repeat(u[which], len(station), axis=0), marks, g
            )
            truth[which] = 0.5 * aligned.reshape(-1, len(station)).mean(1) + 0.5 * okay[
                :, which
            ].any(0)
    evidence = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    return dict(
        info=evidence,
        y=truth.tolist(),
        valid=okay.tolist(),
        base=[ba, len(native) - ba],
        edges=candidate[0].edges.tolist(),
    )


def edge_packet(baseline, options, ref, g):
    marked = [ref[k] for k in model.KINDS]
    native = [q for q in baseline["lines"] if q["kind"] in model.KINDS]
    combined = native + [q for q, _ in options]
    valid = paired(
        marked,
        np.array([q["kind"] for q in combined]),
        np.array([q["points"] for q in combined]),
        g,
    )
    return dict(
        x=[x.tolist() for _, x in options],
        native=len(native),
        valid=valid.tolist(),
        matches=assignment(valid[:, : len(native)]),
    )


def develop(job):
    a, t, i, _ = job
    rows = []
    tile = fit.roster.tile_surface(t)
    for r in saved(fit.dev.path(job))["rows"]:
        entry = dict(id=r["id"], split="calibration" if a == "calibration" else "train")
        rows.append(entry)
        view = fit.development_view(r, tile)
        if view is None:
            continue
        _, roof, origin = view
        g = r["g"]
        if model.geometry.hypothesis(roof, g) is None:
            continue
        grid, tie, cell, source = fit.roster.surface(
            tile, r["id"], affinity.translate(roof, *origin), g
        )
        measured = (grid, np.asarray(tie) - origin, cell, source)
        ref = {k: np.asarray(r["ref"][k]).reshape(-1, 2, 2) - origin for k in model.KINDS}
        earlier = relocate(r["base"], origin)
        straight = {**relocate(r["current"], origin), "jointLayout": r["layout"]}
        with Image.open(fit.dev.WORK / "training-photos" / (r["id"] + ".png")) as im:
            field = None
            for mode, source in zip(MODES, (None, measured), strict=True):
                if field is None:
                    field = model.parent.parent.plane.field_model.infer(im, roof, g)
                base = model.previous.complete(im, roof, g, field, straight, earlier, source)
                cand = model.geometry.candidate(im, roof, g, source)
                if cand is not None:
                    entry[mode] = packet(cand, base, ref, g)
                    opts = model.face_edges.proposals(
                        im, roof, g, base, source, cand, model.proximity
                    )
                    if opts:
                        entry["edge_" + mode] = edge_packet(base, opts, ref, g)
    compressed(WORK / f"fit-{a}-{t}-{i}.json.gz", rows)
    print(a, t, i, len(rows), sum("aerial" in r for r in rows), flush=True)


def fit_edges(data, mode, feature, head, rule):
    candidates = {"train": [], "calibration": []}
    for r in data:
        packet = r.get("edge_" + mode)
        if not packet or r[mode]["info"][feature] is None:
            continue
        d = {k: np.asarray(v) if v is not None else None for k, v in r[mode]["info"].items()}
        if model.selection(d, model.tree_scores(d[feature], head), rule) is None:
            candidates[r["split"]].append(packet)
    count = {k: len(v) for k, v in candidates.items()}
    train = candidates["train"]
    if not train:
        return 2.0, {}, dict(candidateRoofs=count, calibration=dict(addedMatches=0, addedFalse=0))
    x = np.concatenate([p["x"] for p in train])
    y = []
    for p in train:
        n = len(p["x"])
        valid = np.asarray(p["valid"], bool).reshape(-1, p["native"] + n)
        # Only reward a fold that adds a distinct survey match beyond the incumbent lines.
        for j in range(n):
            y.append(assignment(valid[:, [*range(p["native"]), p["native"] + j]]) > p["matches"])
    clf = HistGradientBoostingRegressor(
        max_iter=55,
        min_samples_leaf=10,
        max_leaf_nodes=6,
        learning_rate=0.08,
        l2_regularization=3,
        early_stopping=False,
        random_state=451,
    )
    with threadpool_limits(1):
        clf.fit(x, np.array(y, dtype=float))
    params = export(clf)

    def totals(cases, cut):
        hits = extra = 0
        for p in cases:
            scores = p["scores"]
            keep = np.r_[np.ones(p["native"], bool), scores >= cut]
            valid = np.asarray(p["valid"], bool).reshape(-1, len(keep))
            gained = assignment(valid[:, keep]) - p["matches"]
            hits += gained
            extra += int(np.sum(scores >= cut)) - gained
        return dict(addedMatches=hits, addedFalse=extra)

    for cases in candidates.values():
        for p in cases:
            p["scores"] = model.tree_scores(np.asarray(p["x"]), params)
    best = None
    for cut in (*np.arange(0.3, 1.0, 0.025), 2.0):
        fit, val = (totals(candidates[k], float(cut)) for k in ("train", "calibration"))
        if cut < 2 and (
            fit["addedMatches"] < 4
            or fit["addedMatches"] < 4 * fit["addedFalse"]
            or val["addedMatches"] < 2
            or val["addedFalse"] != 0
        ):
            continue
        key = (val["addedMatches"], fit["addedMatches"] - 4 * fit["addedFalse"], cut)
        if best is None or key > best[0]:
            best = (
                key,
                float(cut),
                dict(
                    train=fit,
                    calibration=val,
                    candidateRoofs=count,
                    trainingEdges=len(y),
                    trainingPositives=sum(y),
                ),
            )
    return best[1], params, best[2]


def learn():
    data = [r for a, t, i, _ in fit.dev.batches() for r in saved(WORK / f"fit-{a}-{t}-{i}.json.gz")]
    train = {r["id"] for r in data if r["split"] == "train"}
    val = {r["id"] for r in data if r["split"] == "calibration"}
    tests = {r["id"] for r in saved(roster.prior.OUT / "drawings.json.gz")}
    tests.update(r["id"] for group in saved(OUT / "footprints.json.gz").values() for r in group)
    if len(train | val) != len(data) or train & val or (train | val) & tests:
        raise ValueError("Fit, calibration and evaluation roofs must be separate")
    book, rules, weights = {}, {}, {}
    for index, mode in enumerate(MODES):
        feature = "native" if mode == "aerial" else "measured"
        tr = [
            r[mode]
            for r in data
            if r["id"] in train and mode in r and r[mode]["info"][feature] is not None
        ]
        ev = [
            r[mode]
            for r in data
            if r["id"] in val and mode in r and r[mode]["info"][feature] is not None
        ]
        x = np.concatenate([r["info"][feature] for r in tr])
        y = np.concatenate([r["y"] for r in tr])
        head = HistGradientBoostingRegressor(
            max_iter=70,
            max_leaf_nodes=12,
            min_samples_leaf=16,
            learning_rate=0.065,
            l2_regularization=5,
            early_stopping=False,
            random_state=452 + index,
        )
        with threadpool_limits(1):
            head.fit(x, y)
        params = export(head)
        weights.update({mode + "_" + k: v for k, v in params.items()})
        cases = []
        for r in ev:
            d = {k: np.asarray(v) if v is not None else None for k, v in r["info"].items()}
            scores = model.tree_scores(d[feature], params)
            cases.append(
                (
                    d,
                    scores,
                    np.array(r["valid"], bool).reshape(-1, len(scores)),
                    r["base"],
                    np.array(r["edges"]),
                )
            )
        best = None
        for required, gate, cut, anchor in product(
            (0.48, 0.62, 0.74, 0.85),
            (0.48, 0.60, 0.72, 0.84, 0.94),
            (0.24, 0.36, 0.48, 0.60, 0.72),
            (0.36, 0.48, 0.58, 0.68),
        ):
            rule = dict(backbone=required, layout=gate, line=cut, anchor=anchor)
            hits, fp, used = 0, 0, 0
            for d, pred, valid, baseline, edges in cases:
                keep = model.selection(d, pred, rule)
                if keep is None:
                    continue
                keep = model.connected(keep, edges, d["lengths"])
                n = assignment(valid[:, keep])
                hits += n - baseline[0]
                fp += int(keep.sum()) - n - baseline[1]
                used += 1
            key = (
                int(fp <= 0 and hits >= 0),
                hits - 1.8 * max(0, fp) - 0.30 * fp,
                hits,
                -fp,
                used,
                gate,
                cut,
            )
            if best is None or key > best[0]:
                best = key, rule, dict(changed=used, matchesDelta=hits, falseDelta=fp)
        rules[mode] = best[1]
        edge_threshold, edge_head, edge_results = fit_edges(
            data, mode, feature, params, rules[mode]
        )
        rules[mode]["edge"] = edge_threshold
        if edge_threshold <= 1:
            weights.update({"edges" + mode + "_" + k: v for k, v in edge_head.items()})
        book[mode] = dict(
            eligibleTraining=len(tr),
            eligibleCalibration=len(ev),
            trainingFolds=len(y),
            calibration=best[2],
            faceEdges=edge_results,
        )
    save_arrays(model.WEIGHTS, **weights)
    atomic_json(
        OUT / "training.json",
        dict(trainingIds=sorted(train), calibrationIds=sorted(val), evidence=book, rules=rules),
    )
    atomic_json(
        model.CARD,
        dict(
            version=model.VERSION,
            sha256=model.identity(),
            rules=rules,
            training=model.DIGEST(OUT / "training.json"),
        ),
    )
    print(rules, book, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["data", "fit"])
    stage = p.parse_args().stage
    if stage == "data":
        with ProcessPoolExecutor(6, initializer=fit.roster.init) as pool:
            list(pool.map(develop, fit.dev.batches()))
    else:
        learn()
