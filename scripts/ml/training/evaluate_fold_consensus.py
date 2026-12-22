"""Score both successive verifiers against the same surveyed roofs and a sealed Bern strip."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import cv2

from .. import roof_fold_consensus as model
from .. import roof_fold_review as guard
from ..scene_training import atomic_json
from . import confirm_fold_safeguard as confirmation
from . import evaluate_fold_endpoints as evaluation
from . import reserve_fold_consensus as reserved
from .evaluate_parallel_folds import inspect_edits
from .evaluate_roof_crests import read
from .evaluate_valley_network import layers
from .fit_fold_endpoints import REPORT as PREVIOUS
from .fit_fold_endpoints import WORK, iterator, jobs
from .fit_parallel_folds import controls
from .fit_valley_network import case_keys
from .prepare_direct_valleys import digest
from .prepare_fold_consensus import records
from .prepare_parallel_folds import compressed, saved

STAGES = (*evaluation.STAGES, "v17")
REPORT = PREVIOUS.parent / "fold-consensus-v17"


FINAL_STAGES = (*STAGES, "v17.1")
FINAL = REPORT.parent / "fold-review-v17-1"


def versions(photo, roof, g, base):
    v = model.hypotheses(photo, roof, g, base, model.releases())
    for t, layer in layers(base).items():
        inspect_edits(layer, layers(v["v17"])[t])
    return v


def guarded_versions(photo, roof, g, base):
    v = versions(photo, roof, g, base)
    v["v17.1"] = guard.protect(photo, roof, g, v, model.releases()[1][1])
    for t, layer in layers(base).items():
        inspect_edits(layer, layers(v["v17.1"])[t])
    return v


def local(guarded=False):
    stages = FINAL_STAGES if guarded else STAGES
    target = FINAL if guarded else REPORT
    mod = guard if guarded else model
    if guarded:
        guard.registered(guard.REGISTRATION.read_bytes(), model.REGISTRATION.read_bytes())
    evaluation.local(
        guarded_versions if guarded else versions,
        stages,
        target,
        mod.REGISTRATION,
        "guarded" if guarded else "consensus",
    )
    prior = read((REPORT if guarded else PREVIOUS) / "flagged-results.json")
    rows = read(target / "flagged-results.json")["roofs"]
    if len(rows) != 12 or any(
        a["points"] != b["points"] or any(a["states"][s] != b["states"][s] for s in stages[:-1])
        for a, b in zip(prior["roofs"], rows, strict=True)
    ):
        raise ValueError("Original flagged-pair results differ")


def evaluate(job_info):
    split, job, guarded = job_info
    stages = FINAL_STAGES if guarded else STAGES
    cv2.setNumThreads(1)
    release = model.releases()
    old, (card16, weights16), card17 = release
    rows = []
    if split == "blind":
        stream = records(
            job[0],
            work=confirmation.WORK,
            directory=confirmation.DIRECTORY,
            manifest=confirmation.MANIFEST,
        )
    else:
        stream = records(job[0]) if split == "sealed" else iterator(split, job)
    for uid, photo, roof, g, refs, classify, base in stream:
        v = model.hypotheses(photo, roof, g, base, release)
        if guarded:
            v["v17.1"] = guard.protect(photo, roof, g, v, weights16)
        for tier, layer in layers(base).items():
            inspect_edits(layer, layers(v[stages[-1]])[tier])
        damage = n = 0
        if classify is None:
            frame = model.endpoint.Aerial(photo, roof, g)
            graph, pairs, real = controls(frame, refs)
            n = len(real)
            prior, xx = evaluation.measure(frame, graph, pairs, old)
            probs = model.endpoint.infer(xx, weights16)
            interim = model.endpoint.decide(graph, pairs, prior, probs, xx, card16["policy"])
            new = model.decide(graph, pairs, prior, interim, probs, xx, g, card17["policy"])
            if guarded:
                signals = {}
                for pair, x, pred in zip(pairs, xx, probs, strict=True):
                    i, j = pair.indices
                    for k, (a, b) in enumerate(((i, j), (j, i))):
                        signals[graph["lines"][a]["id"], graph["lines"][b]["id"]] = (
                            x[k],
                            pred[k],
                            pred[1 - k],
                        )
                new = guard.safeguard(
                    graph, prior, interim, new, lambda a, b, table=signals: table.get((a, b))
                )
            removed = {r["withdrawn"] for r in new["parallelResolutions"]}
            damage = sum(any(graph["lines"][i]["id"] in removed for i in p) for p in real)
        city, ident = case_keys(job, [uid])[0]
        rows.append(
            dict(
                id=ident,
                region=city,
                split=split,
                area=job,
                surveyPairs=n,
                surveyLost=damage,
                **evaluation.compare(v, refs, roof, g, classify is None, classify, stages),
            )
        )
    print(split, job[0], len(rows), flush=True)
    return rows


def cached_area(arg):
    split, job, guarded = arg
    active = guard if guarded else model
    source = confirmation if guarded else reserved
    cache = source.WORK / "evaluation" / (split + "-" + "-".join(job) + ".json.gz")
    binding = [
        digest(active.REGISTRATION),
        digest(__file__),
        digest(evaluation.__file__),
        digest(source.MANIFEST),
        digest((REPORT if guarded else PREVIOUS) / "held-out.json"),
    ]
    if cache.exists():
        entry = saved(cache)
        if entry["binding"] == binding:
            return entry["rows"]
    rows = evaluate(arg)
    compressed(cache, dict(binding=binding, rows=rows))
    return rows


def previous_scores(r, before, stages=evaluation.STAGES):
    if (
        before["area"] != list(r["area"])
        or before["split"] != r["split"]
        or before["surveyPairs"] != r["surveyPairs"]
    ):
        return False
    for t in evaluation.TIERS:
        a, b = before[t], r[t]
        for stage in stages:
            if a["closePairs"][stage] != b["closePairs"][stage]:
                return False
            if stage != "v14" and a["decisions"][stage] != b["decisions"][stage]:
                return False
            for k in evaluation.KINDS:
                if a[k][stage].keys() != b[k][stage].keys() or any(
                    abs(v - b[k][stage][f]) > 1e-5 for f, v in a[k][stage].items()
                ):
                    return False
    return True


def regional(workers, guarded=False):
    cv2.setNumThreads(1)
    active, source, parent, target, stages = (
        (guard, confirmation, REPORT, FINAL, FINAL_STAGES)
        if guarded
        else (model, reserved, PREVIOUS, REPORT, STAGES)
    )
    if guarded:
        guard.registered(guard.REGISTRATION.read_bytes(), model.REGISTRATION.read_bytes())
    registration = digest(active.REGISTRATION)
    card = read(active.REGISTRATION)
    baseline = read(parent / "held-out.json")
    archive = parent / "held-out-roofs.json.gz"
    if (
        baseline["registration"] != card["parent"]
        or baseline["ledger"] != digest(archive)
        or card["reservedGeography"] != digest(source.MANIFEST)
    ):
        raise ValueError("Evaluation sources differ from the frozen release")
    prev = {(r["region"], r["id"]): r for r in saved(archive)}
    train = set(map(tuple, read(WORK / "fit.json")["ids"]))
    validation = {
        tuple(r["id"])
        for j in jobs("validation")
        for r in saved(WORK / "validation" / ("-".join(j) + ".json.gz"))["rows"]
    }

    def fingerprint(s):
        return hashlib.sha256(json.dumps(sorted(s)).encode()).hexdigest()

    if (
        fingerprint(train) != read(model.endpoint.REGISTRATION)["trainIds"]
        or fingerprint(validation) != card["validation"]["ids"]
    ):
        raise ValueError("Development roster changed")
    areas = [(s, j) for s in ("regression", "additional", "confirmation") for j in jobs(s)]
    areas += [("sealed", (t, "v17-bern")) for t in reserved.TILES]
    if guarded:
        areas.append(("blind", (confirmation.TILE, "guard-bern")))
    areas = [(s, j, guarded) for s, j in areas]
    if workers == 1:
        rows = [row for area in areas for row in cached_area(area)]
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = [row for area in pool.map(cached_area, areas) for row in area]
    seen = set()
    for r in rows:
        key = (r["region"], r["id"])
        if key in seen or key in train or key in validation:
            raise ValueError("Physical roof repeated across splits")
        seen.add(key)
        if r["split"] != ("blind" if guarded else "sealed"):
            if not previous_scores(r, prev.pop(key), stages[:-1]):
                raise ValueError(f"Earlier test results differ on {key}")
        elif key in prev:
            raise ValueError("Reserved roof is in an earlier test")
    if prev or digest(active.REGISTRATION) != registration or train & validation:
        raise ValueError("Incomplete or changed release")
    cohorts = dict(
        previous=[r for r in rows if r["split"] in ("regression", "additional")],
        extension=[r for r in rows if r["split"] == "confirmation"],
        sealed=[r for r in rows if r["split"] == "sealed"],
    )
    if guarded:
        cohorts["blind"] = [r for r in rows if r["split"] == "blind"]
    if not all(cohorts.values()):
        raise ValueError("Empty test population")
    out = {}
    for name, batch in cohorts.items():
        out[name] = dict(
            roofs=len(batch),
            totals=evaluation.totals(batch, stages),
            surveyPairs=sum(r["surveyPairs"] for r in batch),
            surveyLost=sum(r["surveyLost"] for r in batch),
            regions={
                city: evaluation.totals([r for r in batch if r["region"] == city], stages)
                for city in sorted({r["region"] for r in batch})
            },
        )
    ledger = target / "held-out-roofs.json.gz"
    compressed(ledger, rows)
    atomic_json(
        target / "held-out.json",
        dict(
            registration=registration, previous=baseline["ledger"], ledger=digest(ledger), sets=out
        ),
    )
    print("Completed", [(k, v["roofs"]) for k, v in out.items()], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("local", "regional", "replay"))
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--guarded", action="store_true")
    args = p.parse_args()
    if args.action == "local":
        local(args.guarded)
    elif args.action == "replay":
        areas = [(s, j) for s in ("regression", "additional", "confirmation") for j in jobs(s)]
        with ProcessPoolExecutor(args.workers) as pool:
            count = sum(
                len(rows)
                for rows in pool.map(cached_area, [(s, j, args.guarded) for s, j in areas])
            )
            print("Replayed", count, "roofs", flush=True)
    else:
        regional(args.workers, args.guarded)
