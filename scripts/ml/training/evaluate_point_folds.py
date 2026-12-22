"""Freeze the point-based roof correction and compare it with v20.1 on reserved stepped roofs."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import fold_retrace
from .. import roof_point_folds as model
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from . import christchurch_roof_returns as raw
from . import reserve_plane_roofs as fresh
from . import roof_return_judge as evidence
from . import roof_return_judge_data as newer
from . import weak_ridge_cases as cases
from .evaluate_roof_crests import read
from .evaluate_valley_network import layers
from .evaluate_weak_ridges import ridge_pairs
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import compressed
from .trace_height_ridges import inputs

REPORT = Path("docs/mooroolbark-residential/point-verified-folds-v21")
LEDGER = REPORT / "per-roof.json.gz"
SCORES = REPORT / "scores.json"
POLICY = dict(
    faceResidualM=0.085,
    axisToleranceM=0.32,
    ridgeMaxGrade=0.078,
    hipMinGrade=0.16,
    pairResidualM=0.08,
    maxParallelLengthRatio=0.72,
)
TIERS = ("automatic", "review")
BENCHES = ("dense", "metreGrid")


def freeze():
    binding = dict(
        version=model.VERSION,
        parent=digest(model.parent.REGISTRATION),
        code=digest(model.__file__),
        policy=POLICY,
        reservation=digest(fresh.MANIFEST),
        pointSource=digest(raw.REGISTER),
        verificationCommit=newer.COMMIT,
        judgeCode=digest(evidence.__file__),
        reference="Aerial segments independently classified by the 2024–25 survey",
    )
    if model.REGISTRATION.exists() and read(model.REGISTRATION) != binding:
        raise ValueError("A frozen model, threshold or confirmation input changed")
    atomic_json(model.REGISTRATION, binding)
    print("Frozen point model", digest(model.REGISTRATION), flush=True)


def metrics(refs, lines, g, classify):
    pairmap = ridge_pairs(lines, refs, g)
    out = dict(
        closeRidgePairs=len(pairmap), sameReferencePairs=sum(v == "same" for v in pairmap.values())
    )
    for code, kind in enumerate(cases.KINDS, 1):
        truth = (np.asarray(refs[kind]) * g).tolist()
        pixels = [r["points"] for r in lines if r["kind"] == kind]
        guessed = (np.asarray(pixels) * g).tolist()
        matches = line_match_pairs(truth, guessed)
        matched = {j for _, j in matches}
        extra = [p for j, p in enumerate(pixels) if j not in matched]
        extra_labels = classify(extra)
        # Partially labelled roofs: other confirmed type or smooth face is a false positive.
        # A further line claiming a reference already matched is a duplicate false positive.
        duplicate = {
            j for j, p in enumerate(extra) if line_match_pairs(truth, [(np.array(p) * g).tolist()])
        }
        wrong = sum(j in duplicate or (v >= 0 and v != code) for j, v in enumerate(extra_labels))
        same = sum(v == code and j not in duplicate for j, v in enumerate(extra_labels))
        out[kind] = dict(
            reference=len(truth),
            drawn=len(guessed),
            matched=len(matches),
            missed=len(truth) - len(matches),
            false=int(wrong),
            unsupported=len(extra) - int(wrong) - int(same),
            otherSupported=int(same),
            duplicate=int(len(duplicate)),
            lengthM=sum(
                coverage([truth[i]], [guessed[j]])["human"]["matchedM"] for i, j in matches
            ),
            referenceM=sum(np.linalg.norm(np.diff(p, axis=0)) for p in truth),
        )
    return out


def job(row):
    cv2.setNumThreads(1)
    uid = row["id"]
    im, roof, g, bounds = inputs(uid)
    c = cases.case(uid, row["split"], im, roof, g, bounds)
    if c.history.source == c.judge.source:
        raise ValueError("Inference and judging cannot use the same survey")
    early = raw.points(uid, bounds, g)
    baseline = model.parent.predict(im, roof, g, c.history)
    changed = model.apply(baseline, roof, g, early, im)
    # Both drawings are final before loading any evaluation return or constructing a reference.
    latest = newer.points(uid, bounds, g)
    judge = evidence.Judge(latest, g)
    native, _ = fold_retrace.extract(im, roof, g)
    dense = evidence.references(native, judge)
    grid = c.references()
    record = dict(
        id=uid,
        split=row["split"],
        area=row["cluster"],
        nativeLines=len(native),
        oldPoints=len(early),
        verificationPoints=len(latest),
    )
    for bench, refs, classify in (
        ("dense", dense, judge.classify),
        ("metreGrid", grid, c.classify),
    ):
        panels = {}
        for tier in TIERS:
            one, two = (layers(gr)[tier] for gr in (baseline, changed))
            before = metrics(refs, one["lines"], g, classify)
            after = metrics(refs, two["lines"], g, classify) if two["pointPlaneEdits"] else before
            original = set(ridge_pairs(one["lines"], refs, g))
            new = set(ridge_pairs(two["lines"], refs, g))
            panels[tier] = dict(before=before, after=after, newClosePairs=len(new - original))
        record[bench] = panels
    record["edits"] = {t: layers(changed)[t]["pointPlaneEdits"] for t in TIERS}
    return record


def aggregate(rows, bench, tier):
    summary = {}
    for side in ("before", "after"):
        all_kinds = {}
        for kind in cases.KINDS:
            tally = Counter()
            for r in rows:
                tally.update(r[bench][tier][side][kind])
            all_kinds[kind] = {k: round(v, 5) for k, v in tally.items()}
        summary[side] = {
            **all_kinds,
            **{
                q: sum(r[bench][tier][side][q] for r in rows)
                for q in ("closeRidgePairs", "sameReferencePairs")
            },
        }
    summary["newClosePairs"] = sum(r[bench][tier]["newClosePairs"] for r in rows)
    return summary


def run(workers):
    card, checkpoint = model.release(
        model.REGISTRATION.read_bytes(), model.parent.REGISTRATION.read_bytes()
    )
    if (
        card["reservation"] != digest(fresh.MANIFEST)
        or card["pointSource"] != digest(raw.REGISTER)
        or card["verificationCommit"] != read(newer.REGISTER)["commit"]
        or card["judgeCode"] != digest(evidence.__file__)
    ):
        raise ValueError("Frozen evidence has changed")
    fresh_reg, roster = fresh.roster()
    prior = [dict(r, split="named") for r in newer.selection() if r["id"] in newer.SUBJECTS]
    if len(prior) != 2 or len(set(r["id"] for r in roster + prior)) != len(roster) + 2:
        raise ValueError("Repeated trial or a missing named roof")
    directories = (
        raw.WORK
        / "scores"
        / (checkpoint + "-" + digest(newer.REGISTER)[:12] + "-" + digest(__file__)[:12])
    )
    directories.mkdir(parents=True, exist_ok=True)
    work = []
    for r in prior + roster:
        if not (directories / (r["id"] + ".json")).is_file():
            work.append(r)
    with ProcessPoolExecutor(workers) as pool:
        for i, r in enumerate(pool.map(job, work), 1):
            atomic_json(directories / (r["id"] + ".json"), r)
            if i % 10 == 0:
                print(i, "of", len(work), "roof comparisons ready", flush=True)
    rows = [read(directories / (r["id"] + ".json")) for r in prior + roster]
    compressed(LEDGER, rows)
    summary = {}
    for panel in ("named", "point-plane-test"):
        selected = [r for r in rows if r["split"] == panel]
        summary[panel] = dict(
            roofs=len(selected),
            areas=len({r["area"] for r in selected}),
            withReference={
                k: sum(r["dense"]["review"]["before"][k]["reference"] > 0 for r in selected)
                for k in cases.KINDS
            },
            **{b: {t: aggregate(selected, b, t) for t in TIERS} for b in BENCHES},
        )
    if summary["point-plane-test"]["areas"] != fresh_reg["areas"]:
        raise ValueError("Incomplete geographic trial")
    atomic_json(
        SCORES,
        dict(
            model=checkpoint,
            ledger=digest(LEDGER),
            rawSource=digest(raw.REGISTER),
            verification=digest(newer.REGISTER),
            sets=summary,
        ),
    )
    print(SCORES, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["freeze", "evaluate"])
    cli.add_argument("--workers", type=int, default=5)
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run(args.workers)
