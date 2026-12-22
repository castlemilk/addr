"""Freeze and compare earlier-flight models on a new, footprint-selected stepped-roof panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from hashlib import sha256
from inspect import getsource
from pathlib import Path

import cv2
import numpy as np

from .. import fold_retrace
from .. import roof_fold_junctions as model
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..scene_training import atomic_json
from . import christchurch_roof_returns as raw
from . import evaluate_crest_spans as prior
from . import evaluate_point_folds as scoring
from . import junction_survey_check as check
from . import reserve_junction_roofs as fresh
from . import roof_return_judge_data as later
from . import weak_ridge_cases as cases
from .evaluate_roof_crests import read
from .evaluate_valley_network import layers
from .evaluate_weak_ridges import ridge_pairs
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import compressed, saved
from .trace_height_ridges import inputs

OUT = Path("docs/mooroolbark-residential/registered-junctions-v23")
WORK = Path(".run/roof-junctions-v23")
SCORES = OUT / "scores.json"
LEDGER = OUT / "per-roof.json.gz"
BENCH = ("dense", "registered", "metreGrid")
VERSIONS = ("default", "before", "after")


def freeze():
    card = dict(
        version=model.VERSION,
        parent=digest(model.parent.REGISTRATION),
        parentInputProtection=digest(model.parent.__file__),
        code=digest(model.__file__),
        reservation=digest(fresh.MANIFEST),
        source=digest(fresh.EARLY),
        previousLedger=digest(prior.LEDGER),
        verificationCommit=later.COMMIT,
        judge=digest(check.survey.__file__),
        alignment=digest(check.__file__),
        scoring=digest(scoring.__file__),
        evaluation=digest(__file__),
        inputLoader=sha256(getsource(inputs).encode()).hexdigest(),
        defaultGate=dict(
            baseline="v21",
            tier="automatic",
            panels=["unseen", "replay72", "replay80"],
            checks=["dense", "registered"],
            rule="For each roof-line type and panel, at most 0.01 m continuous coverage loss, no additional misses, confirmed false lines, or new close ridge pairs.",
        ),
    )
    if model.REGISTRATION.exists() and read(model.REGISTRATION) != card:
        raise ValueError("Frozen junction evaluation, data or model changed")
    atomic_json(model.REGISTRATION, card)
    print("Frozen", digest(model.REGISTRATION), flush=True)


@cache
def previous():
    if read(prior.SCORES)["ledger"] != digest(prior.LEDGER):
        raise ValueError("Prior ledger changed")
    return {r["id"]: r for r in saved(prior.LEDGER)}


def study_rows(holdout):
    a = [dict(r, split="replay80") for r in fresh.previous.prior.roster()[1]]
    b = [dict(r, split="replay72") for r in fresh.previous.roster()[1]]
    rows = a + b + (fresh.roster()[1] if holdout else [])
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated building in benchmark")
    return rows


def sources(group):
    if group == "unseen":
        return fresh.EARLY, fresh.LATE
    if group == "replay72":
        return fresh.previous.EARLY, fresh.previous.LATE
    return raw.REGISTER, later.REGISTER


def measure(refs, lines, g, classify):
    result = scoring.metrics(refs, lines, g, classify)
    for kind in cases.KINDS:
        truth = np.asarray(refs[kind]) * g
        guesses = [np.asarray(row["points"]) * g for row in lines if row["kind"] == kind]
        result[kind]["continuousM"] = coverage(truth, guesses)["human"]["matchedM"]
    return result


def job(row, *, development=False):
    cv2.setNumThreads(1)
    uid, split = row["id"], row["split"]
    im, roof, g, b, original = inputs(uid, original=True)
    early, late = sources(split)
    xyz = raw.points(uid, b, g, register=early)
    history = cases.surface("older", b, roof, g)
    base = model.parent.parent.parent.predict(im, roof, g, history)
    default = model.parent.parent.apply(base, roof, g, xyz, im)
    before = model.parent.apply(im, roof, g, default, xyz)
    fn = model.refine if development else model.apply
    after = fn(im, roof, g, before, xyz, original)
    # Both drawings are complete before any reference or second-flight points are read.
    c = cases.case(uid, split, im, roof, g, b)
    if history.source == c.judge.source:
        raise ValueError("Reference survey cannot be used for prediction")
    pts = later.points(uid, b, g, register=late)
    fixed, registered, fixed_refs, reg_refs = check.reference_sets(
        im, roof, g, pts, fold_retrace.extract(im, roof, g)[0]
    )
    record = dict(
        id=uid,
        split=split,
        area=row["cluster"],
        fittedRegistration=registered.fitted,
        translation=registered.shift.tolist(),
    )
    tiers = list(map(layers, (default, before, after)))
    for bench, refs, judge in (
        ("dense", fixed_refs, fixed.classify),
        ("registered", reg_refs, registered.classify),
        ("metreGrid", c.references(), c.classify),
    ):
        record[bench] = {}
        for t in scoring.TIERS:
            drawings = [v[t]["lines"] for v in tiers]
            panel = {}
            for i, (label, drawing) in enumerate(zip(VERSIONS, drawings, strict=True)):
                panel[label] = (
                    panel[VERSIONS[i - 1]]
                    if i and drawings[i - 1] == drawing
                    else measure(refs, drawing, g, judge)
                )
            if uid in previous() and bench in ("dense", "metreGrid"):
                archive = previous()[uid][bench][t]
                for label, old_label in (("default", "before"), ("before", "after")):
                    for k, v in archive[old_label].items():
                        measured = panel[label][k]
                        if isinstance(v, dict):
                            measured = {f: measured[f] for f in v}
                        if measured != v:
                            raise ValueError(f"Historic {bench} {k} differs on {uid}")
                if (
                    abs(panel["before"]["ridge"]["continuousM"] - archive["afterNearbyRidgeM"])
                    > 1e-5
                ):
                    raise ValueError("Historical covered distance changed")
            pairs = [ridge_pairs(lines, refs, g) for lines in drawings]
            panel["newClosePairs"] = len(set(pairs[2]) - set(pairs[1]))
            panel["newVsDefault"] = len(set(pairs[2]) - set(pairs[0]))
            record[bench][t] = panel
    record["edits"] = {t: tiers[2][t]["junctionEdits"] for t in scoring.TIERS}
    return record


def summary(rows):
    out = dict(
        roofs=len(rows),
        areas=len({r["area"] for r in rows}),
        registeredRoofs=sum(r["fittedRegistration"] for r in rows),
        changed={k: sum(bool(r["edits"][k]) for r in rows) for k in scoring.TIERS},
    )
    for bench in BENCH:
        out[bench] = {}
        for tier in scoring.TIERS:
            p = {"newClosePairs": sum(r[bench][tier]["newClosePairs"] for r in rows)}
            for version in VERSIONS:
                p[version] = {
                    kind: {
                        f: round(sum(r[bench][tier][version][kind][f] for r in rows), 5)
                        for f in rows[0][bench][tier][version][kind]
                    }
                    for kind in cases.KINDS
                }
                for k in ("closeRidgePairs", "sameReferencePairs"):
                    p[version][k] = sum(r[bench][tier][version][k] for r in rows)
            p["newVsDefault"] = sum(r[bench][tier]["newVsDefault"] for r in rows)
            out[bench][tier] = p
    return out


def development_job(row):
    return job(row, development=True)


def run(workers, development=False):
    if development:
        sig = digest(model.__file__)
    else:
        freeze()
        card, sig = model.release(
            model.REGISTRATION.read_bytes(), model.parent.REGISTRATION.read_bytes()
        )
        if (
            read(fresh.LATE)["commit"] != card["verificationCommit"]
            or read(fresh.LATE)["reservation"] != card["reservation"]
        ):
            raise ValueError("Unexpected verification survey")
    rows = study_rows(not development)
    cache_tag = "-".join(
        [
            sig[:16],
            digest(__file__)[:10],
            digest(check.__file__)[:10],
            ("development" if development else digest(fresh.LATE)[:10]),
        ]
    )
    directory = WORK / "runs" / cache_tag
    directory.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (directory / (r["id"] + ".json")).exists()]
    with ProcessPoolExecutor(workers) as pool:
        for i, r in enumerate(
            pool.map(development_job if development else job, todo, chunksize=1), 1
        ):
            atomic_json(directory / (r["id"] + ".json"), r)
            if i % 12 == 0:
                print(i, "/", len(todo), "compared", flush=True)
    records = [read(directory / (r["id"] + ".json")) for r in rows]
    results = {
        split: summary([r for r in records if r["split"] == split])
        for split in sorted({r["split"] for r in rows})
    }
    if development:
        atomic_json(WORK / "development-scores.json", results)
        print(directory, flush=True)
        return
    compressed(LEDGER, records)
    atomic_json(
        SCORES,
        dict(
            release=sig,
            prior=card["parent"],
            reservation=card["reservation"],
            verification=digest(fresh.LATE),
            ledger=digest(LEDGER),
            sets=results,
        ),
    )
    print(SCORES, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "develop", "evaluate"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run(args.workers, args.action == "develop")
