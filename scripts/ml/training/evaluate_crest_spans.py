"""Compare v21 and the frozen endpoint correction on identical inputs and independent laser references."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from .. import fold_retrace
from .. import roof_crest_spans as model
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..scene_training import atomic_json
from . import christchurch_roof_returns as raw
from . import evaluate_point_folds as earlier
from . import reserve_span_roofs as fresh
from . import roof_return_judge as judge
from . import roof_return_judge_data as later
from . import weak_ridge_cases as cases
from .evaluate_roof_crests import read
from .evaluate_valley_network import layers
from .evaluate_weak_ridges import ridge_pairs
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import compressed, saved
from .trace_height_ridges import inputs

OUTPUT = Path("docs/mooroolbark-residential/crest-endpoints-v22")
LEDGER = OUTPUT / "per-roof.json.gz"
SCORES = OUTPUT / "scores.json"
WORK = Path(".run/roof-end-spans-v22")


def freeze():
    reg = dict(
        version=model.VERSION,
        parent=digest(model.parent.REGISTRATION),
        code=digest(model.solver.__file__),
        reservation=digest(fresh.MANIFEST),
        source=digest(fresh.EARLY),
        earlierSource=digest(raw.REGISTER),
        validationSurvey=later.COMMIT,
        judge=digest(judge.__file__),
        scoring=digest(earlier.__file__),
        archivedLedger=digest(earlier.LEDGER),
    )
    if model.REGISTRATION.exists() and read(model.REGISTRATION) != reg:
        raise ValueError("Frozen checkpoint or comparison dependencies changed")
    atomic_json(model.REGISTRATION, reg)
    print("Frozen", digest(model.REGISTRATION), flush=True)


@cache
def previous():
    if read(earlier.SCORES)["ledger"] != digest(earlier.LEDGER):
        raise ValueError("The previous evaluation changed")
    return {r["id"]: r for r in saved(earlier.LEDGER)}


def nearby_ridge_length(truth, lines, g):
    proposals = [np.asarray(r["points"]) * g for r in lines if r["kind"] == "ridge"]
    return coverage(truth, proposals)["human"]["matchedM"]


def job(row):
    cv2.setNumThreads(1)
    uid = row["id"]
    unseen = row["split"] == "unseen"
    im, roof, g, bounds = inputs(uid)
    # No later survey data enters either version.
    history = cases.surface("older", bounds, roof, g)
    old_points = raw.points(uid, bounds, g, register=fresh.EARLY if unseen else raw.REGISTER)
    pre = model.parent.parent.predict(im, roof, g, history)
    base = model.parent.apply(pre, roof, g, old_points, im)
    candidate = model.apply(im, roof, g, base, old_points)
    c = cases.case(uid, row["split"], im, roof, g, bounds)
    if history.source == c.judge.source:
        raise ValueError("Benchmark used an inference survey for verification")
    independent = judge.Judge(
        later.points(uid, bounds, g, register=fresh.LATE if unseen else later.REGISTER), g
    )
    refs = judge.references(fold_retrace.extract(im, roof, g)[0], independent)
    result = dict(id=uid, area=row["cluster"], split=row["split"])
    for benchmark, refs_for, check in (
        ("dense", refs, independent.classify),
        ("metreGrid", c.references(), c.classify),
    ):
        result[benchmark] = {}
        for tier in earlier.TIERS:
            a, b = (layers(v)[tier]["lines"] for v in (base, candidate))
            before = earlier.metrics(refs_for, a, g, check)
            if uid in previous() and before != previous()[uid][benchmark][tier]["after"]:
                raise ValueError(f"Archived v21 scores do not replay: {uid} {tier} {benchmark}")
            after = earlier.metrics(refs_for, b, g, check) if a != b else before
            pairs_a = ridge_pairs(a, refs_for, g)
            pairs_b = ridge_pairs(b, refs_for, g)
            # Credit physical proximity even when a small endpoint move flips an entire
            # one-to-one match. Duplicate marks receive no additional length.
            truth = np.asarray(refs_for["ridge"]) * g

            nearby_before = nearby_ridge_length(truth, a, g)
            result[benchmark][tier] = dict(
                before=before,
                after=after,
                beforeNearbyRidgeM=nearby_before,
                afterNearbyRidgeM=nearby_ridge_length(truth, b, g) if a != b else nearby_before,
                newClosePairs=len(set(pairs_b) - set(pairs_a)),
                beforeShared=[list(k) for k, v in pairs_a.items() if v == "same"],
                afterShared=[list(k) for k, v in pairs_b.items() if v == "same"],
            )
    result["edits"] = {k: layers(candidate)[k]["crestSpanEdits"] for k in earlier.TIERS}
    return result


def summarize(rows):
    result = dict(
        roofs=len(rows),
        areas=len({r["area"] for r in rows}),
        changedRoofs={t: sum(bool(r["edits"][t]) for r in rows) for t in earlier.TIERS},
        **{b: {t: earlier.aggregate(rows, b, t) for t in earlier.TIERS} for b in earlier.BENCHES},
    )
    for bench in earlier.BENCHES:
        for tier in earlier.TIERS:
            for key in ("beforeNearbyRidgeM", "afterNearbyRidgeM"):
                result[bench][tier][key] = sum(r[bench][tier][key] for r in rows)
    return result


def evaluate(workers):
    card, sig = model.release(
        model.REGISTRATION.read_bytes(), model.parent.REGISTRATION.read_bytes()
    )
    freeze()
    if (
        read(fresh.LATE)["commit"] != card["validationSurvey"]
        or read(fresh.LATE)["reservation"] != card["reservation"]
    ):
        raise ValueError("Independent verification data differ from the reserved survey")
    test = fresh.roster()[1]
    archive = fresh.prior.roster()[1]
    if {r["id"] for r in test} & set(previous()):
        raise ValueError("Repeated test roof")
    rows = [dict(r, split="replay") for r in archive] + test
    location = (
        WORK
        / "scores"
        / "-".join(
            (sig, digest(__file__)[:12], digest(model.__file__)[:12], digest(fresh.LATE)[:12])
        )
    )
    location.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (location / (r["id"] + ".json")).exists()]
    with ProcessPoolExecutor(workers) as pool:
        for i, r in enumerate(pool.map(job, todo), 1):
            atomic_json(location / (r["id"] + ".json"), r)
            if i % 12 == 0:
                print(i, "of", len(todo), "roofs compared", flush=True)
    records = [read(location / (r["id"] + ".json")) for r in rows]
    if len({r["id"] for r in records}) != len(rows):
        raise ValueError("Missing or repeated result")
    compressed(LEDGER, records)
    panel = {
        name: summarize([r for r in records if r["split"] == name]) for name in ("replay", "unseen")
    }
    targets = [
        r for r in records if r["split"] == "replay" and r["dense"]["review"]["beforeShared"]
    ]
    if sum(len(r["dense"]["review"]["beforeShared"]) for r in targets) != 7:
        raise ValueError("The seven incident pairs no longer replay")
    atomic_json(
        SCORES,
        dict(
            release=sig,
            prior=card["parent"],
            ledger=digest(LEDGER),
            reservation=card["reservation"],
            verification=digest(fresh.LATE),
            scoring=card["scoring"],
            inputProtection=digest(model.__file__),
            sets=panel,
            flagged=summarize(targets),
        ),
    )
    print(SCORES, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "evaluate"])
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        evaluate(args.workers)
