"""Follow each original missed reference from candidate generation through the finished drawing."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations

import cv2
import numpy as np

from .. import evaluate_valleys as human
from .. import roof_seam_guard as guard
from ..scene_training import atomic_json
from . import confirm_seam_valleys as final
from . import evaluate_seam_valleys as study

cases, model = study.cases, study.model
OUT = study.OUT


def matching(preds, ref):
    # Use exactly the public evaluator's three geometric tolerances, also for individual candidates.
    return np.array([bool(human.line_match_pairs([ref], [p.tolist()])) for p in preds], bool)


def compare_references(current, other):
    p, q = np.asarray(current), np.asarray(other)
    u, length = model.evidence.previous.unit(p)
    v, span = model.evidence.previous.unit(q)
    along = np.sort((q - p[0]) @ u)
    common = max(0, min(length, along[1]) - max(0, along[0]))
    return dict(
        referenceAngleDeg=round(float(np.degrees(np.arccos(np.clip(abs(u @ v), 0, 1)))), 3),
        referenceOffsetM=round(
            float(abs((q.mean(0) - p[0]) @ model.evidence.previous.normal(u))), 4
        ),
        shorterReferenceOverlap=round(float(common / min(length, span)), 4),
    )


def review(key, im, roof, g, refs, *, confirmation=False):
    source = final if confirmation else study
    version = source.VERSIONS[-1]
    frozen = source.drawings()[key]
    by_tier = frozen["versions"]
    before = cases.base(key[2], key[1], im, roof, g)
    bundle = model.evidence.pool(im, roof, g, before)
    _, weights, _ = model.registered()
    scores = model.score_bundle(bundle, weights)
    policy = study.read(model.REGISTRATION)["policy"]["automatic"]
    refs = (np.array(refs) * g).tolist()
    lines = {
        v: [r for r in value["automatic"]["lines"] if r["kind"] == "valley"]
        for v, value in by_tier.items()
    }
    forecasts = {
        v: (np.array([r["points"] for r in rows]) * g).tolist() for v, rows in lines.items()
    }
    pairs = {v: dict(human.line_match_pairs(refs, p)) for v, p in forecasts.items()}
    review_pairs = {}
    for v, tiers in by_tier.items():
        q = [r["points"] for r in tiers["review"]["lines"] if r["kind"] == "valley"]
        review_pairs[v] = dict(human.line_match_pairs(refs, (np.asarray(q) * g).tolist()))
    marks = cases.earlier_diagnostic().get(key, ())
    missed29 = {i + 1 for i in range(len(refs)) if i not in pairs["v29.1"]}
    if missed29 != {r["mark"] for r in marks}:
        raise ValueError("Original missed reference IDs changed")
    rechecks = []
    active = by_tier[version]["automatic"]["lines"]
    locks = model.geometry.guard.pending(before["automatic"])
    for r in marks:
        i = r["mark"] - 1
        match = matching(bundle.points * g, refs[i])
        offered = np.array([kind != "crest" for kind in bundle.kinds], dtype=bool)
        inds = np.flatnonzero(match & offered)
        types = sorted({bundle.kinds[j] for j in inds})
        sorted_inds = sorted(inds, key=lambda j: -scores[j])
        best = sorted_inds[0] if sorted_inds else None
        matched = i in pairs[version]
        shared = dict(
            sharedWithMark=None,
            referenceAngleDeg=None,
            referenceOffsetM=None,
            shorterReferenceOverlap=None,
        )
        taken = [
            k
            for k, j in pairs[version].items()
            if k != i and human.line_match_pairs([refs[i]], [forecasts[version][j]])
        ]
        if not matched and taken:
            shared.update(
                sharedWithMark=taken[0] + 1, **compare_references(refs[i], refs[taken[0]])
            )
        if matched:
            reason = "matched once in drawing"
        elif not len(inds):
            reason = "no matching aerial candidate"
        elif taken:
            reason = "same predicted line assigned to another reference"
        else:
            reasons = []
            for j in sorted_inds:
                p = bundle.points[j]
                near = [
                    r
                    for r in active
                    if r["kind"] == "valley" and model.same_fold(p, np.array(r["points"]), g)
                ]
                if scores[j] < (policy["move"] if near else policy["add"]):
                    reasons.append("below calibrated score")
                elif any(model.protected(r, locks) for r in near):
                    reasons.append("protected valley already present")
                elif any(
                    model.geometry.seams.conflict(p, [np.array(r["points"])], g)
                    for r in active
                    if r not in near
                ):
                    reasons.append("crosses or duplicates an active fold")
                elif near:
                    reasons.append("competing valley placement or shared endpoint")
                else:
                    reasons.append("competing hypothesis or drawing safeguard")
            reason = next((s for s in reasons if s != "below calibrated score"), reasons[0])
        coverage = {
            v: round(human.coverage([refs[i]], preds)["human"]["matchedM"], 3)
            for v, preds in forecasts.items()
        }
        rechecks.append(
            dict(
                panel=key[0],
                region=key[1],
                roof=key[2],
                mark=i + 1,
                oldGroup="skipped" if r["matchingCandidateTypes"] else "absent",
                newCandidates=len(inds),
                contextCrests=int(np.sum(match & ~offered)),
                evidenceEligible=sum(
                    bundle.kinds[j] != "skeleton"
                    or bundle.features[j, model.INDEX["native_coverage"]] >= 0.55
                    for j in inds
                ),
                kinds="|".join(types),
                bestScore=round(float(scores[best]), 4) if best is not None else None,
                rankByScoreOnRoof=1 + int(np.sum(offered & (scores > scores[best])))
                if best is not None
                else None,
                matched=matched,
                reviewBefore=i in review_pairs["v29.1"],
                reviewAfter=i in review_pairs[version],
                reason=reason,
                **shared,
                referenceM=round(float(np.linalg.norm(np.diff(refs[i], axis=0))), 3),
                beforeM=coverage["v29.1"],
                afterM=coverage[version],
            )
        )
    lost = [i + 1 for i in pairs["v29.1"] if i not in pairs[version]]
    return rechecks, lost


def regional(job, *, confirmation=False):
    cv2.setNumThreads(1)
    return [
        (k, *review(k, im, r, g, refs, confirmation=confirmation))
        for k, im, r, g, refs, _ in cases.regional(job, only_misses=True)
    ]


def old_one(uid, *, confirmation=False):
    k, im, r, g, refs, _ = cases.old_panel(uid)
    return k, *review(k, im, r, g, refs, confirmation=confirmation)


def geometry_audit(frozen, version):
    output = Counter()
    for r in frozen.values():
        for t in cases.TIERS:
            before = r["versions"]["v29.1"][t]["lines"]
            after = r["versions"][version][t]
            old = {v["id"]: v for v in before}
            if not after["edits"]:
                continue
            for edit in after["edits"]:
                output[(t, edit["method"])] += 1
            for a, b in combinations(after["lines"], 2):
                old_a, old_b = (old.get(v["id"]) for v in (a, b))
                if old_a == a and old_b == b:
                    continue
                if not guard.collides(a, b, r["g"]):
                    continue
                if old_a and old_b and guard.collides(old_a, old_b, r["g"]):
                    continue
                output[(t, "newConflicts")] += 1
    return {
        t: {k: output[t, k] for k in ("add", "replace", "withdraw", "newConflicts")}
        for t in cases.TIERS
    }


def run(workers, confirmation=False):
    source = final if confirmation else study
    out = source.OUT
    version = source.VERSIONS[-1]
    with ProcessPoolExecutor(workers) as pool:
        rows = [
            r
            for b in pool.map(
                partial(regional, confirmation=confirmation), sorted(cases.fit.old.jobs("test"))
            )
            for r in b
        ]
        rows.extend(
            pool.map(
                partial(old_one, confirmation=confirmation),
                sorted(k[2] for k in cases.earlier_diagnostic() if k[0] in ("confirmation", "new")),
            )
        )
    rows.extend(
        (k, *review(k, im, r, g, refs, confirmation=confirmation))
        for k, im, r, g, refs, _ in cases.local()
    )
    branches = [b for _, batch, _ in rows for b in batch]
    with (out / "branch-recheck.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(branches[0]))
        writer.writeheader()
        writer.writerows(branches)
    totals = {}
    for grp in ("absent", "skipped"):
        subset = [r for r in branches if r["oldGroup"] == grp and r["panel"] != "human"]
        totals[grp] = dict(
            original=len(subset),
            candidates=sum(r["newCandidates"] > 0 for r in subset),
            matched=sum(r["matched"] for r in subset),
            reviewBefore=sum(r["reviewBefore"] for r in subset),
            reviewAfter=sum(r["reviewAfter"] for r in subset),
            outcomes=dict(Counter(r["reason"] for r in subset)),
        )
    historical = study.read(out / "results.json")["groups"]["Historical 371"]["automatic"]
    recovered = sum(x["matched"] for x in totals.values())
    lost = historical[version]["missed"] - historical["v29.1"]["missed"] + recovered
    if [totals[k]["original"] for k in ("absent", "skipped")] != [30, 8] or lost < 0:
        raise ValueError("Incomplete historical branch recheck")
    result = dict(
        seal=study.digest(source.SEAL),
        metrics=study.digest(out / "results.json"),
        branches=study.digest(out / "branch-recheck.csv"),
        original=totals,
        previousMatchesLost=lost,
        geometry=geometry_audit(source.drawings(), version),
    )
    atomic_json(out / "branch-recheck.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--confirmation", action="store_true")
    args = cli.parse_args()
    run(args.workers, args.confirmation)
