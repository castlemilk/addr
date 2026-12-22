"""Select on development geography, freeze the model, and replay v5 alongside it on disjoint roofs."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import valley_endpoints as ends
from . import valley_traces as model
from .evaluate_fold_retrace import read
from .evaluate_valley_endpoints import external_metrics
from .evaluate_valley_review import OUT as PREVIOUS
from .evaluate_valley_review import eave_arrivals, pixel_references, verify_reference_sources
from .scene_training import atomic_json
from .training import valley_review_confirmation as v6
from .training import valley_trace_regions as regions
from .training.train_fold_retrace import save_arrays
from .training.train_valley_endpoints import labeled_roofs
from .training.train_valley_review import archive
from .training.train_valley_traces import baseline
from .training.valley_endpoint_cases import batches, snapshot, source_digest
from .training.valley_review_confirmation import checksum

WORK = regions.WORK
OUT = PREVIOUS.parent / "valley-traces"
POLICIES = (
    (1.0, 0.45, 0.76, 1.0, -1.0, 1.0),
    (1.0, 0.45, 0.86, 1.0, -1.0, 1.0),
    (1.35, 0.72, 0.82, 0.45, -1.0, 1.0),
    (1.35, 0.45, 0.82, 0.18, -0.025, 1.0),
    (1.35, 0.45, 0.90, 0.18, -0.025, 1.0),
    (1.0, 0.45, 0.86, 0.45, -0.025, 1.0),
    (1.0, 0.6, 0.80, 0.45, -1.0, 0.45),
    (1.0, 0.3, 0.86, 1.0, -1.0, 0.45),
    (1.0, 0.45, 0.92, 1.0, -1.0, 0.48),
    (1.35, 0.58, 0.88, 0.45, -0.04, 0.60),
    (1.0, 2.0, 0.86, 1.0, -1.0, 1.0),
    (1.0, 0.45, 1.10, 0.18, -0.025, 1.0),
)
MODEL_KEYS = (
    "matched",
    "missed",
    "confirmedFalsePositives",
    "unresolved",
    "matchedM",
    "markedM",
    "drawn",
    "unmatchedOnTrough",
)
TIP_KEYS = ("referenceTips", "onMatchedBranches", "reachingCorrectEave")


def cases(job):
    key, region = job
    if region.startswith("v7-"):
        # Only called for the final test after the weights, processing code, policy and sources are frozen.
        yield from ((v, None) for v in regions.roofs(job))
        return
    if region.startswith(("new-", "sealed-")):
        saved = read(v6.WORK / (key + "-snapshot.json"))
        if saved["signature"]["source"] != checksum(v6.registration(region)):
            raise ValueError("The source of a historical roof changed")
        roofs = saved["roofs"]
        stream = v6.fresh_roofs(job)
    else:
        roofs = archive(*job)
        stream = labeled_roofs(job)
    for val in stream:
        yield val, roofs[val[0]]


def frozen():
    registration = read(model.WEIGHTS.with_suffix(".json"))
    if (
        registration["checkpointSha256"] != checksum(model.WEIGHTS)
        or registration["inferenceSha256"] != checksum(Path(model.__file__))
        or registration["freshSources"] != [checksum(regions.SWISS), checksum(regions.LINZ)]
    ):
        raise ValueError("Model or verification geography changed since freeze")
    return registration


def score_set(lines, refs, world, types, pix, roof, g, bern):
    points = np.asarray([r["points"] for r in lines]).reshape(-1, 2, 2)
    coords = world(points).tolist()
    res, pairs = external_metrics(refs, coords, types(points), bern)
    return {
        **{k: res[k] for k in MODEL_KEYS},
        **eave_arrivals(pix, lines, pairs, roof.boundary, g),
    }, dict(pairs)


def focus_by_building():
    focus = read(PREVIOUS / "target-branches.json")
    result = defaultdict(dict)
    for row in focus["bern"] + focus["christchurch"]:
        result[(row["area"], row["building"])][row["mark"]] = row
    return result


def run_identity(stage, job):
    k, r = job
    if r.startswith("v7-"):
        src = checksum(regions.SWISS if r.endswith("bern") else regions.LINZ)
    elif r.startswith(("new-", "sealed-")):
        src = checksum(v6.registration(r))
    else:
        src = source_digest(k, r)
    return dict(
        source=src,
        weights=checksum(WORK / "compared.npz" if stage == "calibrate" else model.WEIGHTS),
        inference=checksum(Path(model.__file__)),
        policy=POLICIES if stage == "calibrate" else None,
    )


def evaluate(task):
    stage, job = task
    k, region = job
    if stage == "calibrate":
        with np.load(WORK / "compared.npz", allow_pickle=False) as d:
            params = dict(d)
        policies = POLICIES
    else:
        frozen()
        params, _ = model.checkpoint()
        policies = (params["policy"],)
    historical = stage == "history"
    previous = {}
    if historical:
        old = read(v6.WORK / (k + "-" + region + "-results.json"))
        previous = {r["building"]: r for r in old["roofs"]}
    focus = focus_by_building() if historical else {}
    aggregate = defaultdict(Counter)
    records = []
    for case, saved in cases(job):
        ident, image, roof, g, refs, world, types = case
        snap = saved or snapshot(image, roof, g)
        tr, checks = baseline(snap, image, roof, g)
        drawing = tr["lines"]
        typed = [r for r in drawing if r.get("kind") == "valley"]
        pix = pixel_references(refs, world)
        bern = region.endswith("bern")
        if checks:
            pts, src, x = model.proposals(image, roof, g, checks, drawing)
            values = model.estimates(x, params)
            pairs, contrast = model.swaps(pts, x, values, checks, drawing, g)
            probability = model.pair_estimates(contrast, params) if pairs else None
        edges = ends.context(image, roof, g) if typed or checks else None
        old, match = score_set(typed + checks, refs, world, types, pix, roof, g, bern)
        if historical:
            expected = previous[ident]
            if (
                expected["marked"] != len(refs)
                or any(old[key] != expected["beforeTwo"][key] for key in MODEL_KEYS)
                or any(old[key] != expected["eaveEnds"]["before"][key] for key in TIP_KEYS)
            ):
                raise ValueError("Different v5 result on archived roof " + ident)
        aggregate["v5"].update(old)
        aggregate["v5"].update(roofs=1, marked=len(refs))
        landing_cache = {}
        scoring_cache = {}
        draw_cache = {}
        for p, policy in enumerate(policies):
            threshold = policy[2]
            if threshold not in draw_cache:
                draw_cache[threshold] = model.land(
                    typed, edges, roof, drawing, g, params, threshold
                )
            current = draw_cache[threshold]
            ids = model.select(pairs, probability, values, len(checks), policy) if checks else []
            queue = []
            for i in ids:
                tag = (i, threshold)
                if tag not in landing_cache:
                    row = model.selected_rows([i], pts, src, checks, values)
                    landing_cache[tag] = model.land(
                        row, edges, roof, drawing, g, params, threshold
                    )[0]
                queue.append(landing_cache[tag])
            if len(queue) != len(checks):
                raise ValueError("Review slots changed")
            lines = current + queue
            signature = tuple(tuple(np.asarray(row["points"]).ravel()) for row in lines)
            if signature not in scoring_cache:
                scoring_cache[signature] = score_set(lines, refs, world, types, pix, roof, g, bern)
            score, hits = scoring_cache[signature]
            name = str(p)
            aggregate[name].update(score)
            aggregate[name].update(roofs=1, marked=len(refs))
            if stage == "calibrate":
                continue
            f = []
            for n, old_target in focus.get((k, ident), {}).items():
                i = n - 1
                f.append(
                    dict(
                        mark=n,
                        historicBefore=old_target["earlier"] if "earlier" in old_target else None,
                        v5=i in match,
                        v6=bool(old_target["after"]),
                        v7=i in hits,
                        source=lines[hits[i]].get("source") if i in hits else None,
                    )
                )
            records.append(
                dict(
                    area=k,
                    building=ident,
                    marked=len(refs),
                    reviewSlots=len(queue),
                    before=old,
                    after=score,
                    gained=[i + 1 for i in sorted(hits.keys() - match.keys())],
                    lost=[i + 1 for i in sorted(match.keys() - hits.keys())],
                    selectedSources=[r["source"] for r in queue],
                    focus=f,
                )
            )
    if historical and len(records) != len(previous):
        raise ValueError("Historical roof set incomplete")
    path = WORK / (stage + "-" + k + "-" + region + ".json")
    atomic_json(
        path, dict(job=list(job), binding=run_identity(stage, job), scores=aggregate, rows=records)
    )
    print(stage, k, aggregate["v5"]["roofs"], flush=True)


def regions_for(stage):
    if stage == "calibrate":
        return batches("validation")
    if stage == "verify":
        return regions.jobs()
    return batches("heldout") + batches("confirmation") + v6.fresh_jobs() + v6.fresh_jobs(True)


def grouping(stage):
    groups = defaultdict(lambda: defaultdict(Counter))
    records = []
    ids = set()
    for k, r in regions_for(stage):
        data = read(WORK / (stage + "-" + k + "-" + r + ".json"))
        if data.get("binding") != json.loads(json.dumps(run_identity(stage, (k, r)))):
            raise ValueError("Evaluation binding changed for " + k)
        area = "Bern" if r.endswith("bern") else "Christchurch"
        for variant, score in data["scores"].items():
            groups[area][variant].update(score)
        for row in data["rows"]:
            identity = (area, row["building"])
            if identity in ids:
                raise ValueError("Physical roof repeated")
            ids.add(identity)
            records.append(dict(region=area, **row))
    return groups, records


def freeze():
    groups, _ = grouping("calibrate")
    trials = []
    for i, p in enumerate(POLICIES):
        differences = []
        for region in ("Bern", "Christchurch"):
            old, new = groups[region]["v5"], groups[region][str(i)]
            differences.append({k: new[k] - old[k] for k in old})
        # Prefer policies improving both regions. Penalize both contradicted and unverified proposals.
        passed = all(
            d["missed"] <= 0
            and d["matchedM"] >= 0
            and d["confirmedFalsePositives"] <= 0
            and d["unresolved"] <= 0
            and d["reachingCorrectEave"] >= 0
            for d in differences
        )
        utility = sum(
            (
                -2 * d["missed"]
                + d["matchedM"] / 4
                - 0.35 * d["confirmedFalsePositives"]
                - 0.30 * d["unresolved"]
                + 0.35 * d["reachingCorrectEave"]
            )
            / max(1, groups[region]["v5"]["marked"])
            for d, region in zip(differences, ("Bern", "Christchurch"), strict=True)
        )
        trials.append(
            dict(index=i, policy=list(p), metAll=passed, utility=utility, deltas=differences)
        )
    selected = max(trials, key=lambda t: (t["metAll"], t["utility"]))
    with np.load(WORK / "compared.npz", allow_pickle=False) as d:
        weights = dict(d)
    save_arrays(model.WEIGHTS, **weights, policy=np.array(selected["policy"]))
    registration = dict(
        **read(WORK / "training.json"),
        swapTraining=read(WORK / "swap-training.json"),
        checkpointSha256=checksum(model.WEIGHTS),
        inferenceSha256=checksum(Path(model.__file__)),
        freshSources=[checksum(regions.SWISS), checksum(regions.LINZ)],
        policy=selected,
        validation=groups,
        compared=trials,
    )
    atomic_json(model.WEIGHTS.with_suffix(".json"), registration)
    print(json.dumps(selected, indent=2))


def collect(stage):
    locked = frozen()
    groups, records = grouping(stage)
    summary = {region: {"v5": scores["v5"], "v7": scores["0"]} for region, scores in groups.items()}
    report = dict(
        checkpointSha256=locked["checkpointSha256"],
        comparison="v5 versus v7, same review slots",
        groups=summary,
        areas=[list(j) for j in regions_for(stage)],
        focus=[
            dict(area=r["area"], building=r["building"], **f) for r in records for f in r["focus"]
        ],
    )
    OUT.mkdir(parents=True, exist_ok=True)
    raw = gzip.compress(json.dumps(records, separators=(",", ":")).encode(), mtime=0)
    target = OUT / (stage + "-roofs.json.gz")
    tmp = target.with_suffix(".tmp")
    tmp.write_bytes(raw)
    tmp.replace(target)
    report["perRoofSha256"] = hashlib.sha256(raw).hexdigest()
    atomic_json(OUT / (stage + ".json"), report)
    print(json.dumps(summary, indent=2))


def verify_sources():
    bound = frozen()
    verify_reference_sources()
    swiss = read(regions.SWISS)
    receipt = read(WORK / "bern/survey-partitions.json")
    if (
        receipt["source"] != swiss["buildings"]["sha256"]
        or checksum(WORK / "bern/bern.citygml.zip") != receipt["source"]
    ):
        raise ValueError("Fresh Swiss survey changed")
    for key, spec in swiss["tiles"].items():
        if (
            checksum(WORK / "bern" / (key + ".roofs.json")) != receipt["partitions"][key]
            or checksum(WORK / "bern" / (key + ".tif")) != spec["sha256"]
        ):
            raise ValueError("Fresh survey partition or image changed")
    nz = read(regions.LINZ)
    outlines = regions.LINZ.with_suffix(".geojson.gz")
    if checksum(outlines) != nz["footprintsSha256"]:
        raise ValueError("Fresh footprint registration changed")
    frozen_outlines = json.loads(gzip.decompress(outlines.read_bytes()))
    for key, spec in nz["windows"].items():
        if (
            read(WORK / "nz/outlines" / (key + ".geojson")) != frozen_outlines[key]
            or checksum(WORK / "nz/windows" / (key + ".png")) != spec["imageSha256"]
        ):
            raise ValueError("Fresh Christchurch observation changed")
    seen = set()

    def add(region, ids):
        for ident in ids:
            roof = (region, str(ident))
            if roof in seen:
                raise ValueError("Repeated physical roof across splits: " + str(roof))
            seen.add(roof)

    for stage in ("train", "validation"):
        for key, region in batches(stage):
            add("Bern" if region == "bern" else "Christchurch", archive(key, region))
    counts = {}
    for stage in ("history", "verify"):
        path = OUT / (stage + "-roofs.json.gz")
        if checksum(path) != read(OUT / (stage + ".json"))["perRoofSha256"]:
            raise ValueError("Changed scored roof list")
        rows = json.loads(gzip.decompress(path.read_bytes()))
        for row in rows:
            add(row["region"], [row["building"]])
        counts[stage] = len(rows)
    atomic_json(
        OUT / "verification.json",
        dict(
            checkpointSha256=bound["checkpointSha256"],
            freshSources=bound["freshSources"],
            swissSurveySha256=receipt["source"],
            swissPartitions=receipt["partitions"],
            christchurchOutlinesSha256=nz["footprintsSha256"],
            uniquePhysicalRoofs=len(seen),
            scored=counts,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "freeze", "verify", "history", "report"))
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "report":
        for stage in ("verify", "history"):
            collect(stage)
        verify_sources()
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(evaluate, [(args.stage, job) for job in regions_for(args.stage)]))
