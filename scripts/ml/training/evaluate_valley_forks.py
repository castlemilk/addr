"""Reproduce the selected-valleys baseline, seal new pairs, then open the human answers."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from .. import roof_valley_forks as model
from . import evaluate_valley_selection as parent
from . import score_wider_valleys as judge
from .terrace_rim_learning import reference_pairs
from .train_valley_forks import OUT, WORK
from .validate_valley_geographies import digest, read, write

FROZEN = WORK / "drawings"
ALIGNMENT = OUT.parent / "vicmap-long-folds/capture-alignment.json"


def fingerprint():
    return {
        **parent.fingerprint(),
        **{
            p.name: digest(p)
            for p in (
                Path(model.__file__),
                model.MODEL.with_suffix(".json"),
                *model.MODEL.parent.glob(model.VERSION + "-*.npz"),
            )
        },
    }


def freeze():
    FROZEN.mkdir(exist_ok=True, parents=True)
    predictions = parent.FROZEN / "seal.json"
    if digest(predictions) != read(parent.OUT / "comparison.json")["seal"]:
        raise ValueError("Earlier prediction seal changed")
    old = read(predictions)
    tasks = [(r, "test") for r, _ in parent.evaluation()] + [
        (r, "confirmation") for r in read(parent.data.WORK / "confirmation/roster.json")
    ]
    if len(tasks) != len(old["drawings"]) or set(old["drawings"]) != {r["id"] for r, _ in tasks}:
        raise ValueError("Evaluation roster changed")
    for uid, sha in old["drawings"].items():
        if sha != digest(parent.FROZEN / (uid + ".json")):
            raise ValueError("Previous drawing changed")
    code = fingerprint()
    run = partial(parent.draw, successor=model.drawing, folder=FROZEN)
    with ProcessPoolExecutor(6, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        files = dict(pool.map(run, tasks, chunksize=3))
    write(FROZEN / "seal.json", dict(code=code, drawings=files, parent=digest(predictions)))
    print("Sealed", len(files), "predictions")


def audit(pred, truth, baseline, counts):
    skipped = set(range(len(truth))) - set(baseline["matchIndices"])
    seen = set()
    for key in ("photographed", "corners", "accepted"):
        offers = pred["diagnostics"].get(key, [])
        if not offers:
            continue
        paired = reference_pairs(model.arms(np.asarray(offers)), truth).reshape(
            len(offers), 2, len(truth)
        )
        matches = set(np.flatnonzero(paired.any((0, 1))))
        counts[key + "Roofs"] += 1
        counts[key + "Pairs"] += len(offers)
        counts[key + "MissesWithArm"] += len(skipped & matches)
        counts[key + "MissesWithPair"] += len(
            skipped & set(np.flatnonzero(paired[paired.any(2).all(1)].any((0, 1))))
        )
        seen.update(matches)
    counts["noArmInNewPairs"] += len(skipped - seen)
    counts["skippedWithArm"] += len(skipped & seen)


def diagnostic(case, pred, answers, complete, groups, *, offsets, stats):
    case.pop("candidateAudit", None)
    case["replaced"] = pred["replaced"]
    review = pred["diagnostics"].get("outletReview", [])
    if review:
        end = {q["id"]: q["points"][-1] for q in review}
        trial = judge.metric_lines(
            [
                dict(points=[q["points"][0], end[q["id"]]]) if q["id"] in end else q
                for q in case["after"]["lines"]
                if q["kind"] == "valley"
            ],
            pred["g"],
        )
        case["outletReview"] = review
        case["extendedScore"] = judge.score(answers, trial, complete)
    audit(pred, answers["valley"], case["before"]["score"], stats[case["group"]])
    # Remove stale suggestions that would double-draw this pair.
    if case["changes"]:
        case.update(
            suggestions=[],
            nomination=None,
            withNomination=dict(score=case["after"]["score"]),
            additionalReviewMatches=0,
        )
    if case["group"] != "signed-fold-test":
        return
    uid = case["id"]
    record = offsets.get(uid, {})
    variant = dict(case)
    if record.get("twoChecksAgree"):
        # Independent, previously archived photo registration, applied only AFTER freezing.
        offset = np.asarray(record["featureOffsetMetres"])
        shifted = {
            key: (np.asarray(v).reshape(-1, 2, 2) + offset).tolist() for key, v in answers.items()
        }
        g = pred["g"]
        aligned = dict(
            offset=offset.tolist(),
            metres=record["offsetM"],
            reference=(np.asarray(shifted["valley"]) / g).tolist(),
        )
        for arm in ("before", "after"):
            lines = judge.metric_lines([q for q in case[arm]["lines"] if q["kind"] == "valley"], g)
            aligned[arm] = dict(score=judge.score(shifted, lines, complete))
            variant[arm] = aligned[arm]
        case["aligned"] = aligned
        if review:
            aligned["extendedScore"] = judge.score(shifted, trial, complete)
        groups[uid + "-aligned"].append(variant)
        # Independent sensitivity check using the second, patch-based estimate.
        patch = dict(case)
        patches = {
            key: (np.asarray(v).reshape(-1, 2, 2) + record["patchOffsetMetres"]).tolist()
            for key, v in answers.items()
        }
        for arm in ("before", "after"):
            lines = judge.metric_lines([q for q in case[arm]["lines"] if q["kind"] == "valley"], g)
            patch[arm] = dict(score=judge.score(patches, lines, complete))
        groups[uid + "-patches"].append(patch)
    groups["local-registration-check"].append(variant)


def score():
    offsets = read(ALIGNMENT)["roofs"]
    stats = defaultdict(Counter)
    parent.score(
        folder=FROZEN,
        output=OUT,
        baseline=parent.OUT,
        mode="valleyforks",
        verify=fingerprint,
        supplement=partial(diagnostic, offsets=offsets, stats=stats),
    )
    result = read(OUT / "comparison.json")
    result["registrationSha256"] = digest(ALIGNMENT)
    result["pairAudit"] = dict(stats)
    write(OUT / "comparison.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("draw", "score", "both"))
    stage = p.parse_args().stage
    cv2.setNumThreads(1)
    if stage != "score":
        freeze()
    if stage != "draw":
        score()
