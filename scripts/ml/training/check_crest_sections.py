"""Evaluate the finished-line section check; keep its first-time roofs separate from the known failures."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import cv2
import numpy as np

from .. import roof_crest_sections as model
from ..scene_training import atomic_json
from . import confirm_topology_roofs as panel
from . import evaluate_topology_crests as initial
from .prepare_parallel_folds import compressed, saved

old = initial.old
digest = initial.digest
VERSIONS = (*initial.VERSIONS, "v27.1")
DRAWINGS = panel.OUT / "drawings.json.gz"
RESCORED = panel.OUT / "refinements.json.gz"
SEAL = panel.OUT / "drawing-seal.json"
REFS = panel.OUT / "references.json.gz"
ROWS = panel.OUT / "per-roof.json.gz"
RESULTS = panel.OUT / "results.json"
FIELDS = (*initial.FIELDS, "surfaceCrestEdits", "withheldSurfaceCrests")


@cache
def changes():
    return saved(initial.CHANGES)


def combine(layers, version):
    return {
        **layers["automatic"],
        "reviewCrests": layers["review"],
        "version": version.VERSION,
        "checkpointSha256": digest(version.REGISTRATION),
    }


def keep(graph):
    return {
        t: initial.keep(graph if t == "automatic" else graph["reviewCrests"], FIELDS)
        for t in old.tiers
    }


def fresh_draw(uid):
    cv2.setNumThreads(1)
    im, roof, g, b, native = panel.inputs(uid)
    xyz = old.ev.bench.raw.points(uid, b, g, register=panel.EARLY)
    baseline = initial.tracer.trace(uid, "v26.2")
    first = model.parent.apply(im, roof, g, baseline, xyz, native)
    final = model.apply(first, xyz, g)
    return uid, {
        v: keep(graph) for v, graph in zip(VERSIONS, (baseline, first, final), strict=True)
    }


def refit_case(uid):
    ds = initial.inputs_for(uid)
    im, roof, g, b, native = ds.inputs(uid)
    xyz = old.ev.bench.raw.points(uid, b, g, register=ds.EARLY)
    prior = initial.baselines()[uid]
    first = {t: changes()[uid].get(t, prior[t]) for t in old.tiers}
    after = keep(model.apply(combine(first, model.parent), xyz, g))
    return uid, {t: r for t, r in after.items() if r["withheldSurfaceCrests"]}


def seal(workers):
    reg = dict(
        version=model.VERSION, code=digest(model.__file__), parent=digest(model.parent.REGISTRATION)
    )
    if model.REGISTRATION.exists() and old.read(model.REGISTRATION) != reg:
        raise ValueError("The confirmed section check changed")
    atomic_json(model.REGISTRATION, reg)
    if old.read(initial.SEAL)["drawings"] != digest(initial.CHANGES):
        raise ValueError("The first drawings changed")
    fresh = panel.roster()[1]
    if fresh.keys() & (initial.baselines().keys() | initial.fitting.archive.selection().keys()):
        raise ValueError("Confirmation contains a development roof")
    freeze = dict(
        model=digest(model.REGISTRATION),
        first=digest(initial.SEAL),
        roster=digest(panel.MANIFEST),
        earlier=digest(panel.EARLY),
    )
    if SEAL.exists():
        if old.read(SEAL) != {**freeze, "fresh": digest(DRAWINGS), "refinements": digest(RESCORED)}:
            raise ValueError("The confirmation drawings changed")
        return
    if panel.LATE.exists():
        raise ValueError("Later flight already opened before sealing")
    with ProcessPoolExecutor(workers) as pool:
        results = dict(pool.map(fresh_draw, sorted(fresh)))
        replay = {k: v for k, v in pool.map(refit_case, sorted(changes())) if v}
    compressed(DRAWINGS, results)
    compressed(RESCORED, replay)
    atomic_json(SEAL, {**freeze, "fresh": digest(DRAWINGS), "refinements": digest(RESCORED)})
    print("Sealed all three versions on", len(fresh), "additional roofs", flush=True)


@cache
def drawings():
    return saved(DRAWINGS), saved(RESCORED)


def layers(uid):
    fresh, delta = drawings()
    if uid in fresh:
        return fresh[uid]
    before = initial.baselines()[uid]
    first = {t: changes().get(uid, {}).get(t, before[t]) for t in old.tiers}
    final = {t: delta.get(uid, {}).get(t, first[t]) for t in old.tiers}
    return dict(zip(VERSIONS, (before, first, final), strict=True))


@cache
def references():
    return {**initial.scoring_inputs()[1], **saved(REFS)}


@cache
def archived_rows():
    return {r["id"]: r for r in saved(initial.ROWS)}


def evaluate(uid):
    known = archived_rows().get(uid)
    ds = initial.inputs_for(uid) if known else panel
    info = ds.roster()[1][uid]
    ref = references()[uid]
    g = ref["g"]
    cloud = old.ev.bench.later.points(
        uid, info["bounds"], g, register=ds.TEST_LATE if ds is old.ev.data else ds.LATE
    )
    joins = [j for j in ref["physicalJoins"] if j["verified"]]
    judge = old.ev.previous.surface.Judge(cloud, g, joins)
    refs = {
        **ref["refs"],
        "valley": [q for q in ref["refs"]["valley"] if judge.verify(q)["accepted"]],
    }
    output = dict(
        id=uid,
        group=known["group"] if known else "confirmation",
        stratum=info.get("stratum"),
        referenceRidges=len(refs["ridge"]),
        joins=len(joins),
    )
    versions = layers(uid)
    for t in old.tiers:
        results = {}
        for v in VERSIONS:
            lines = versions[v][t]["lines"]
            if known and v in initial.VERSIONS:
                results[v] = known[t][v]
            elif v == VERSIONS[-1] and lines == versions["v27"][t]["lines"]:
                results[v] = results["v27"]
            else:
                scored = old.ev.measure(lines, refs, judge, joins, g)
                results[v] = {k: scored[k] for k in old.METRICS}
        last = versions[VERSIONS[-1]][t]
        notes = []
        for line in last["lines"]:
            if line.get("source") != "measuredSurfaceCrest":
                continue
            p = np.asarray(line["points"]) * g
            match = old.ev.bench.scoring.line_match_pairs(
                (np.asarray(refs["ridge"]) * g).tolist(), [p.tolist()]
            )
            typ = int(judge.profile.profile(p))
            notes.append(
                dict(
                    id=line["id"],
                    ends=line["endTypes"],
                    profile=typ,
                    lengthM=float(np.linalg.norm(p[1] - p[0])),
                    outcome="reference"
                    if match
                    else {1: "survey_ridge", 0: "plane", 2: "hip", 3: "valley", -1: "unresolved"}[
                        typ
                    ],
                )
            )
        held = [
            dict(
                id=r["line"]["id"],
                evidence=r["evidence"],
                laterType=int(judge.profile.profile(np.asarray(r["line"]["points"]) * g)),
            )
            for r in last.get("withheldSurfaceCrests", [])
        ]
        output[t] = {**results, "added": notes, "withheld": held}
    return output


def totals(rows):
    groups = {
        "diagnostic": [r for r in rows if r["id"] == initial.TARGET],
        "other199": [r for r in rows if r["group"] == "replay"],
        "first54": [r for r in rows if r["group"] in ("rectangular", "offset", "reentrant")],
        "additional36": [r for r in rows if r["group"] == "confirmation"],
        "all290": rows,
    }
    for kind in ("rectangular", "offset", "reentrant"):
        groups["additional_" + kind] = [r for r in groups["additional36"] if r["stratum"] == kind]
    out = {}
    for name, group in groups.items():
        out[name] = dict(
            roofs=len(group),
            referenceRidges=sum(r["referenceRidges"] for r in group),
            verifiedSteps=sum(r["joins"] for r in group),
        )
        for t in old.tiers:
            data = {v: {m: sum(r[t][v][m] for r in group) for m in old.METRICS} for v in VERSIONS}
            notes = [p for r in group for p in r[t]["added"]]
            data.update(
                added=dict(Counter(p["outcome"] for p in notes)),
                ends=dict(Counter(e for p in notes for e in p["ends"])),
                held=dict(
                    Counter(p["evidence"]["reason"] for r in group for p in r[t]["withheld"])
                ),
                gainRoofs=sum(
                    r[t]["v27.1"]["ridgeM"] > r[t]["v26.2"]["ridgeM"] + 1e-6 for r in group
                ),
                lossRoofs=sum(
                    r[t]["v27.1"]["ridgeM"] < r[t]["v26.2"]["ridgeM"] - 1e-6 for r in group
                ),
            )
            out[name][t] = data
    return out


def verify_confirm(uid):
    return initial.verify_fresh(uid, panel)


def score(workers):
    seal(workers)
    if old.read(panel.LATE)["reservation"] != digest(panel.MANIFEST) or old.read(initial.RESULTS)[
        "perRoof"
    ] != digest(initial.ROWS):
        raise ValueError("Confirmation inputs changed")
    with ProcessPoolExecutor(workers) as pool:
        refs = dict(pool.map(verify_confirm, sorted(panel.roster()[1])))
    compressed(REFS, refs)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(
            pool.map(evaluate, sorted(initial.baselines().keys() | refs.keys()), chunksize=2)
        )
    compressed(ROWS, rows)
    summary = totals(rows)
    atomic_json(
        RESULTS,
        dict(
            sets=summary,
            drawings=digest(SEAL),
            firstScores=digest(initial.RESULTS),
            confirmationFlight=digest(panel.LATE),
            references=digest(REFS),
            perRoof=digest(ROWS),
            evaluator=digest(__file__),
        ),
    )
    with (panel.OUT / "per-roof.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["id", "cohort", "footprint", "tier", "version", "referenceRidges", *old.METRICS]
        )
        for r in rows:
            for t in old.tiers:
                for v in VERSIONS:
                    writer.writerow(
                        [
                            r["id"],
                            r["group"],
                            r["stratum"],
                            t,
                            v,
                            r["referenceRidges"],
                            *(r[t][v][k] for k in old.METRICS),
                        ]
                    )
    for name, row in summary.items():
        print(
            name,
            [
                [
                    round(row["automatic"][v][m], 2)
                    for m in (
                        "ridgeM",
                        "ridgeMissed",
                        "ridgeFalse",
                        "false",
                        "missed",
                        "doubleRidge",
                    )
                ]
                for v in VERSIONS
            ],
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("seal", "score"))
    cli.add_argument("--workers", type=int, default=7)
    args = cli.parse_args()
    (seal if args.stage == "seal" else score)(args.workers)
