"""Seal earlier-flight drawings, then compare the same model versions against the later survey."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import combinations

import cv2
import numpy as np

from .. import roof_endpoint_completion as model
from ..scene_training import atomic_json
from . import endpoint_roofs as data
from . import evaluate_gable_valley_roofs as previous
from . import train_surveyed_endpoints as fit
from .prepare_parallel_folds import compressed, saved

PRED = data.OUT / "drawings.json.gz"
SEAL = data.OUT / "drawing-seal.json"
REFS = data.OUT / "confirmation-references.json.gz"
PER_ROOF = data.OUT / "per-roof.json.gz"
TOTAL = data.OUT / "results.json"
TARGETS = {"2107512", "1938591"}
VERSIONS = ("v23.1", "v24.1", "v25")
bench = previous.old.bench
digest = data.src.digest


def freeze():
    card = dict(
        version=model.VERSION,
        code=digest(model.__file__),
        weights=digest(fit.WEIGHTS),
        parent=digest(model.parent.REGISTRATION),
        training=digest(fit.EVIDENCE),
        earlyTrain=[digest(data.src.EARLY), digest(data.EARLY)],
        laterTrain=[digest(data.src.LATE), digest(data.TRAIN_LATE)],
        trainingCode=digest(fit.__file__),
        reservation=digest(data.MANIFEST),
    )
    if model.REGISTRATION.exists() and bench.read(model.REGISTRATION) != card:
        raise ValueError("Frozen endpoint checkpoint changed")
    if not model.REGISTRATION.exists():
        atomic_json(model.REGISTRATION, card)


@cache
def archived():
    return {r["id"]: r for r in saved(previous.PREDICTIONS)}


def jobs():
    old = sorted(data.previous.roster()[1])
    fresh = sorted(uid for uid, r in data.roster()[1].items() if r["split"] == "confirm")
    if set(old) & set(fresh) or fit.selection().keys() & (set(old) | set(fresh)):
        raise ValueError("Fit, calibration or test overlap")
    return [("replay", uid) for uid in old] + [("fresh", uid) for uid in fresh]


def draw(job):
    cv2.setNumThreads(1)
    group, uid = job
    dataset = data if group == "fresh" else data.previous
    im, roof, g, b, orig = dataset.inputs(uid)
    xyz = bench.raw.points(uid, b, g, register=dataset.EARLY)
    history = bench.cases.surface("older", b, roof, g)
    v23 = model.parent.earlier
    graph = v23.parent.parent.parent.predict(im, roof, g, history)
    graph = v23.parent.parent.apply(graph, roof, g, xyz, im)
    graph = v23.parent.apply(im, roof, g, graph, xyz)
    graph = v23.apply(im, roof, g, graph, xyz, orig)
    versions = previous.old.drawings(im, roof, g, base=graph, xyz=xyz, original=orig)
    versions["v25"] = model.apply(im, roof, g, versions["v24.1"], xyz, orig)
    out = dict(id=uid, group=group, g=g, tile=dataset.roster()[1][uid]["tile"])
    for tier in previous.TIERS:
        out[tier] = {}
        for name in VERSIONS:
            layer = versions[name] if tier == "automatic" else versions[name]["reviewCrests"]
            if (
                group == "replay"
                and name != "v25"
                and layer["lines"] != archived()[uid][tier][name]["lines"]
            ):
                raise ValueError(f"Different baseline drawing on {uid}")
            out[tier][name] = {
                k: layer.get(k, [])
                for k in (
                    "lines",
                    "apexes",
                    "gableAbutments",
                    "endpointCompletionEdits",
                    "parallelChecks",
                    "disputedPairs",
                )
            }
    return out


def seal(workers):
    freeze()
    card = dict(
        model=digest(model.REGISTRATION),
        priorDrawings=digest(previous.SEAL),
        roster=digest(data.MANIFEST),
        early=digest(data.EARLY),
        priorEarly=digest(data.previous.EARLY),
    )
    if SEAL.exists():
        if bench.read(SEAL) != {**card, "drawings": digest(PRED)}:
            raise ValueError("Drawings no longer match their seal")
        return
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(draw, jobs(), chunksize=2))
    compressed(PRED, rows)
    atomic_json(SEAL, {**card, "drawings": digest(PRED)})
    print(len(rows), "roofs frozen before opening the confirmation flight", flush=True)


def fresh_reference(uid):
    cv2.setNumThreads(1)
    im, roof, g, b, orig = data.inputs(uid)
    xyz = bench.later.points(uid, b, g, register=data.TEST_LATE)
    judge = previous.reference.survey.Judge(xyz, g)
    observed = np.concatenate(
        [
            model.parent.earlier.fold_retrace.extract(im, roof, g)[0],
            model.parent.Aerial(im, roof, g, orig).lines / g,
        ]
    )
    refs = {
        k: previous.reference.merge(v, g)
        for k, v in previous.reference.survey.references(observed, judge).items()
    }
    joins = []
    for a0, b0 in combinations(refs["ridge"], 2):
        a, b = np.asarray(a0) * g, np.asarray(b0) * g
        i, j = np.unravel_index(np.argmin(np.linalg.norm(a[:, None] - b, axis=2)), (2, 2))
        a, b = a[[1 - i, i]], b[[j, 1 - j]]
        if not 0.65 < np.linalg.norm(a[1] - b[0]) < 7.5:
            continue
        join = previous.gables.blind_join(a, b, xyz)
        if join["verified"]:
            join["ridges"] = [(a / g).tolist(), (b / g).tolist()]
            join["edge"] = (np.asarray(join["edge"]) / g).tolist()
            centre = np.mean(join["edge"], axis=0) * g
            if not any(
                np.linalg.norm(centre - np.mean(t["edge"], axis=0) * g) < 1.1 for t in joins
            ):
                joins.append(join)
    return dict(id=uid, g=g, refs=refs, physicalJoins=joins, laterReturns=len(xyz))


@cache
def sources():
    return [
        {r["id"]: r for r in saved(p)}
        for p in (PRED, previous.reference.REFERENCES, REFS, previous.RESULT)
    ]


def measure(lines, refs, judge, joins, g):
    score = bench.measure(refs, lines, g, judge.classify)
    ridges = [np.asarray(line["points"]) * g for line in lines if line["kind"] == "ridge"]
    coverage = bench.coverage(np.asarray(refs["ridge"]) * g, ridges)
    s = score["valley"]
    valleys = [line for line in lines if line["kind"] == "valley"]
    labelled = (np.asarray(refs["valley"]) * g).tolist()
    proposed = [(np.asarray(line["points"]) * g).tolist() for line in valleys]
    pairs = bench.scoring.line_match_pairs(labelled, proposed)
    matched = {i for _, i in pairs}
    at = 0
    for i, line in enumerate(valleys):
        if i in matched or not any(
            previous.gables.on_join(line["points"], join["edge"], g) for join in joins
        ):
            continue
        kind = judge.classify([line["points"]])[0]
        if kind != 3:
            at += 1
            if kind < 0 and not bench.scoring.line_match_pairs(labelled, [proposed[i]]):
                s["false"] += 1
                s["unsupported"] -= 1
    return dict(
        false=int(s["false"]),
        missed=int(s["missed"]),
        unresolved=int(s["unsupported"]),
        matched=s["matched"],
        atJoin=at,
        valleyM=s["continuousM"],
        referenceValleys=len(labelled),
        matchedIds=[i for i, _ in pairs],
        ridgeM=coverage["human"]["matchedM"],
        ridgeReferenceM=coverage["human"]["totalM"],
        ridgeDrawnM=coverage["proposed"]["totalM"],
        ridgeFalse=score["ridge"]["false"],
        ridgeMissed=score["ridge"]["missed"],
        doubleRidge=score["sameReferencePairs"],
    )


def audit_edits(layer, refs, joins, g, judge):
    out = []
    for edit in layer["endpointCompletionEdits"]:
        if edit["method"] == "gable_step":
            q = np.asarray(edit["edge"]) * g
            distances = [
                max(min(np.linalg.norm((np.asarray(j["edge"]) * g) - p, axis=1)) for p in q)
                for j in joins
            ]
            out.append(
                dict(
                    kind=edit["method"],
                    confirmed=bool(distances and min(distances) < 0.65),
                    maxTipErrorM=round(min(distances), 4) if distances else None,
                    removed=len(edit["removed"]),
                )
            )
        else:
            lines = [np.asarray(r["after"]["points"]) * g for r in edit["lines"]]
            r, s = lines
            i, j = np.unravel_index(np.argmin(np.linalg.norm(r[:, None] - s, axis=2)), (2, 2))
            target = (r[i] + s[j]) / 2
            truth = (np.asarray(refs["valley"]) * g).tolist()
            pairs = bench.scoring.line_match_pairs(truth, [p.tolist() for p in lines])
            error = None
            if len(pairs) == 2:
                qa, qb = [np.asarray(truth[idx]) for idx, _ in pairs]
                x, y = np.unravel_index(np.argmin(np.linalg.norm(qa[:, None] - qb, axis=2)), (2, 2))
                if np.linalg.norm(qa[x] - qb[y]) <= 1.0:
                    error = float(np.linalg.norm(target - (qa[x] + qb[y]) / 2))
            laterKinds = [
                int(k) for k in judge.classify([r["after"]["points"] for r in edit["lines"]])
            ]
            out.append(
                dict(
                    kind=edit["method"],
                    confirmed=error is not None and error <= 0.65,
                    nodeErrorM=error,
                    laterKinds=laterKinds,
                    beforeGapM=edit["evidence"]["gapBeforeM"],
                    afterGapM=float(np.linalg.norm(r[i] - s[j])),
                )
            )
    return out


def evaluate(job):
    group, uid = job
    drawings, old, fresh, prior = sources()
    doc = drawings[uid]
    ref = (fresh if group == "fresh" else old)[uid]
    dataset = data if group == "fresh" else data.previous
    row = dataset.roster()[1][uid]
    g = doc["g"]
    pts = bench.later.points(
        uid, row["bounds"], g, register=data.TEST_LATE if group == "fresh" else data.previous.LATE
    )
    joins = [j for j in ref["physicalJoins"] if j["verified"]]
    judge = previous.surface.Judge(pts, g, joins)
    refs = {
        **ref["refs"],
        "valley": [q for q in ref["refs"]["valley"] if judge.verify(q)["accepted"]],
    }
    out = dict(id=uid, group=group, tile=doc["tile"], joins=len(joins), laterReturns=len(pts))
    for tier in previous.TIERS:
        out[tier] = {}
        for v in VERSIONS:
            layer = doc[tier][v]
            m = measure(layer["lines"], refs, judge, joins, g)
            if group == "replay" and v != "v25":
                old_ = prior[uid][tier][v]
                if (
                    m["false"] != old_["valley"]["false"]
                    or m["missed"] != old_["valley"]["missed"]
                    or abs(m["ridgeM"] - old_["ridge"]["continuousM"]) > 0.00001
                ):
                    raise ValueError(f"Previous scoring changed on {uid}")
            m["edits"] = audit_edits(layer, refs, joins, g, judge)
            out[tier][v] = m
    return out


def summary(rows):
    totals = dict(
        roofs=len(rows),
        tiles=len({r["tile"] for r in rows}),
        verifiedGables=sum(r["joins"] for r in rows),
    )
    for tier in previous.TIERS:
        totals[tier] = {}
        for v in VERSIONS:
            metrics = [r[tier][v] for r in rows]
            keys = (
                "false",
                "missed",
                "unresolved",
                "matched",
                "referenceValleys",
                "atJoin",
                "valleyM",
                "ridgeM",
                "ridgeReferenceM",
                "ridgeDrawnM",
                "ridgeFalse",
                "ridgeMissed",
                "doubleRidge",
            )
            t = {k: round(sum(m[k] for m in metrics), 4) for k in keys}
            edits = [e for m in metrics for e in m["edits"]]
            t.update(
                gables=sum(e["kind"] == "gable_step" for e in edits),
                valleyJunctions=sum(e["kind"] == "valley_junction" for e in edits),
                confirmedGables=sum(e["kind"] == "gable_step" and e["confirmed"] for e in edits),
                confirmedValleyJunctions=sum(
                    e["kind"] == "valley_junction" and e["confirmed"] for e in edits
                ),
                lostVsBaseline=sum(
                    len(set(r[tier]["v23.1"]["matchedIds"]) - set(r[tier][v]["matchedIds"]))
                    for r in rows
                ),
            )
            totals[tier][v] = t
    return totals


def score(workers):
    seal(workers)
    with ProcessPoolExecutor(workers) as pool:
        refs = list(
            pool.map(fresh_reference, [uid for gp, uid in jobs() if gp == "fresh"], chunksize=2)
        )
    compressed(REFS, refs)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(evaluate, jobs(), chunksize=2))
    compressed(PER_ROOF, rows)
    groups = dict(
        diagnostic=[r for r in rows if r["id"] in TARGETS],
        other118=[r for r in rows if r["group"] == "replay" and r["id"] not in TARGETS],
        replay120=[r for r in rows if r["group"] == "replay"],
        fresh32=[r for r in rows if r["group"] == "fresh"],
        heldout150=[r for r in rows if r["id"] not in TARGETS],
    )
    atomic_json(
        TOTAL,
        dict(
            sets={k: summary(t) for k, t in groups.items()},
            perRoof=digest(PER_ROOF),
            drawings=digest(SEAL),
            references=digest(REFS),
            testSurvey=digest(data.TEST_LATE),
            earlierReferences=digest(previous.reference.REGISTER),
            scorer=digest(__file__),
        ),
    )
    print("Scored the two diagnostic roofs and both reserved panels", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "seal", "score"])
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "seal":
        seal(args.workers)
    else:
        score(args.workers)
