"""Compare frozen v5 and v6 on identical aerials, keeping the same number of review slots per roof."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon

from . import (
    fold_retrace as base,
)
from . import (
    scene_roof_network as network,
)
from . import (
    valley_endpoints,
)
from . import (
    valley_review_model as model,
)
from .evaluate_fold_retrace import EXAMPLE, read
from .evaluate_valley_branches import HISTORY, marks, metric
from .evaluate_valley_endpoints import OUT as PREVIOUS
from .evaluate_valley_endpoints import external_metrics, line_stats, reference_sources, total
from .evaluate_valley_junctions import VARIANTS, views
from .evaluate_valleys import compare, human_cases
from .experiments.roof_benchmark.fold_coverage import coverage
from .experiments.roof_benchmark.reviews import line_match_pairs
from .scene_fold_evidence import REVIEWS, read_review
from .scene_fold_model import compose
from .scene_training import atomic_json
from .training.train_valley_endpoints import labeled_roofs
from .training.train_valley_review import archive
from .training.valley_endpoint_cases import WEST_BERN, batches
from .training.valley_endpoint_cases import WORK as OLD
from .training.valley_review_confirmation import (
    LINZ,
    SEALED_LINZ,
    SEALED_SWISS,
    SWISS,
    WORK,
    checksum,
    fresh_jobs,
    fresh_roofs,
    registration,
)

OUT = PREVIOUS.parent / "valley-review"
NZ_FOCUS = tuple(
    (str(r["building"]), r["mark"])
    for r in read(PREVIOUS / "christchurch-branch-recheck.json")
    if not r["after"]
)


def signature():
    return {
        "before": base.model_identity(review_selection=False),
        "after": base.model_identity(review_selection=True),
        "implementation": base.implementation_digest(),
    }


def cases(job):
    key, region = job
    if region.startswith(("new-", "sealed-")):
        saved = read(WORK / (key + "-snapshot.json"))
        src = checksum(registration(region))
        if saved["signature"] != {
            "source": src,
            "model": base.model_identity(endpoints=False)["checkpointSha256"],
        }:
            raise ValueError("New snapshot source changed")
        roofs = saved["roofs"]
        items = fresh_roofs(job)
    else:
        roofs = archive(*job)
        items = labeled_roofs(job)
    seen = set()
    for ident, im, poly, g, refs, world, types in items:
        rec = roofs[ident]
        tr = rec["trace"]
        seen.add(ident)
        ballot = model.compile_roof(
            rec["shortlist"], rec["previousSurvey"], tr, im, poly, g, tr["lines"]
        )
        yield (ident, im, poly, g, refs, world, types, rec, ballot)
    if seen != set(roofs):
        raise ValueError("Roof set changed")


def pixel_references(refs, world):
    basis = world([[[0, 0], [1, 0]], [[0, 0], [0, 1]]])
    origin = basis[0, 0]
    return (np.asarray(refs).reshape(-1, 2, 2) - origin) @ np.linalg.inv(basis[:, 1] - origin)


def eave_arrivals(refs, lines, matches, boundary, gsd):
    """Only score endpoints where the independent reference itself reaches a footprint edge."""
    ends = (
        shapely.distance(boundary, shapely.points(refs.reshape(-1, 2))).reshape(-1, 2) * gsd <= 0.20
    )
    measured = int(ends.sum())
    matched = 0
    reached = 0
    for i, j in matches:
        at = ends[i]
        if not at.any():
            continue
        predicted = np.asarray(lines[j]["points"])
        if (
            np.linalg.norm(refs[i] - predicted[::-1], axis=1).sum()
            < np.linalg.norm(refs[i] - predicted, axis=1).sum()
        ):
            predicted = predicted[::-1]
        error = np.linalg.norm(refs[i] - predicted, axis=1) * gsd
        edge = shapely.distance(boundary, shapely.points(predicted)) * gsd
        matched += int(at.sum())
        reached += int((at & (error <= 0.35) & (edge <= 0.15)).sum())
    return dict(referenceTips=measured, onMatchedBranches=matched, reachingCorrectEave=reached)


def scores_case(job, case, signals, par):
    key, region = job
    ident, im, poly, g, refs, world, types, snap, ballot = case
    tr = snap["trace"]
    fitted = valley_endpoints.refine(tr, im, poly, g)
    v4 = snap["shortlist"]
    if ballot is None:
        old = v4
        new = v4
    else:
        rows, opts, inc, x = ballot
        selected = model.choice(opts, inc, signals, par["policy"])
        old = [rows[i] for i in inc]
        new = [rows[i] for i in selected]
    old = valley_endpoints.apply_to_checks(old, fitted, g)
    new = valley_endpoints.fit_review_checks(new, fitted, im, poly, g)
    if len(old) != len(new) or len(old) > 2:
        raise ValueError("Review budget differs")
    typed, visible = marks(fitted["lines"], fitted)
    line_sets = dict(
        auto=typed, full=[*typed, *visible], before=[*typed, *old], after=[*typed, *new]
    )
    unique = sorted({tuple(np.asarray(r["points"]).flat) for rs in line_sets.values() for r in rs})
    labels = dict(zip(unique, types(np.array(unique).reshape(-1, 2, 2)), strict=True))
    result = {}
    markmap = {}
    metric_cache = {}
    targets_px = pixel_references(refs, world)
    arrivals = {}
    for name, lines in line_sets.items():
        pix = [r["points"] for r in lines]
        shape = tuple(tuple(np.asarray(p).flat) for p in pix)
        if shape not in metric_cache:
            metric_cache[shape] = external_metrics(
                refs, world(pix).tolist(), [labels[p] for p in shape], region.endswith("bern")
            )
        score, matches = metric_cache[shape]
        if name in ("before", "after"):
            arrivals[name] = eave_arrivals(targets_px, lines, matches, poly.boundary, g)
            result[name + "Two"] = score
            markmap[name] = {i + 1: lines[j]["id"] for i, j in matches}
        else:
            for stage in ("before", "after"):
                result[stage + ("Auto" if name == "auto" else "All")] = score
    historic = [*typed, *v4]
    prior = {
        i + 1: historic[j]["id"]
        for i, j in line_match_pairs(refs, world([r["points"] for r in historic]).tolist())
    }
    focused = []
    targets = (
        (set(prior) ^ set(markmap["before"]))
        if region == "bern" and key not in {k for k, _ in batches("confirmation")}
        else set()
    )
    targets.update(index for building, index in NZ_FOCUS if building == ident)
    for i in sorted(targets):
        ref = refs[i - 1]
        w0 = world([r["points"] for r in line_sets["before"]]).tolist()
        w1 = world([r["points"] for r in line_sets["after"]]).tolist()
        rec = dict(
            building=ident,
            area=key,
            mark=i,
            referenceM=round(float(np.linalg.norm(np.diff(ref, axis=0))), 4),
            earlier=prior.get(i),
            before=markmap["before"].get(i),
            after=markmap["after"].get(i),
            coveredBeforeM=round(coverage([ref], w0)["human"]["matchedM"], 4),
            coveredAfterM=round(coverage([ref], w1)["human"]["matchedM"], 4),
            beforeChecks=old,
            afterChecks=new,
        )
        focused.append(rec)
        target = targets_px[i - 1]
        rec["sourcePixels"] = target.round(3).tolist()
    return dict(
        building=ident,
        area=key,
        marked=len(refs),
        checks=len(new),
        beforeChecks=[r["id"] for r in old],
        afterChecks=[r["id"] for r in new],
        gained=sorted(set(markmap["after"]) - set(markmap["before"])),
        lost=sorted(set(markmap["before"]) - set(markmap["after"])),
        eaveEnds=arrivals,
        **result,
    ), focused


def score(job):
    key, region = job
    par, _ = model.checkpoint()
    stream = iter(cases(job))
    rows = []
    focus = []
    while chunk := list(islice(stream, 48)):
        xs = [b[-1][-1] if b[-1] is not None else None for b in chunk]
        for case, sig in zip(chunk, model.batch_votes(xs, par), strict=True):
            row, details = scores_case(job, case, sig, par)
            rows.append(row)
            focus.extend(details)
    if not region.startswith(("new-", "sealed-")):
        filename = (
            PREVIOUS / (key + ".json")
            if region == "bern"
            else OLD / (key + "-" + region + "-scored.json")
        )
        frozen = {str(r["building"]): r for r in read(filename)["perRoof"]}
        if set(frozen) != {r["building"] for r in rows}:
            raise ValueError("Incomplete v5 replay")
        for r in rows:
            prior = frozen[r["building"]]
            if r["marked"] != prior["marked"]:
                raise ValueError("Reference changed")
            for suffix in ("Auto", "Two", "All"):
                if r["before" + suffix] != prior["after" + suffix]:
                    raise ValueError(
                        f"v5 replay failed on {r['building']} {suffix}: {r['before' + suffix]} != {prior['after' + suffix]}"
                    )
    atomic_json(
        WORK / (key + "-" + region + "-results.json"),
        dict(signature=signature(), roofs=rows, targets=focus),
    )
    print("scored", key, region, len(rows), flush=True)


def local():
    latest = signature()
    archived = {r["object"]: r for r in read(PREVIOUS / "human-edits.json")["perRoof"]}
    output = []
    for rec, s, o, refs, complete, photo in human_cases(Path("data")):
        frozen = archived[o["id"]]
        if (
            frozen["sourceSha256"] != s["image_sha256"]
            or frozen["humanEditSha256"] != rec["reviewSha256"]
        ):
            raise ValueError("Human reference changed")
        row = dict(
            scene=s["id"],
            object=o["id"],
            address=frozen["address"],
            complete=complete,
            referenceSha256=rec["reviewSha256"],
            imageSha256=s["image_sha256"],
        )
        target = [p for k, p in refs if k == "valley"]
        gsd = network.grid(s)[1]
        outside = []
        q = []
        for stage, flag in (("before", False), ("after", True)):
            tr = base.scene_prediction(s, o, photo, review_selection=flag)
            drawing = compose(s, o, photo, tr)
            queue = drawing["reviewQueue"]
            row[stage + "Checks"] = queue
            q.append(len(queue))
            for view, lines in views(drawing["lines"], tr, queue).items():
                pts = metric(lines, s["pixel_to_meters"])
                row[stage + view] = compare(refs, pts, complete)
                if stage == "before" and row[stage + view] != frozen["after" + view]:
                    raise ValueError("Different local baseline")
                if s["id"] == "house-25822" and view == "All":
                    matches = line_match_pairs(target, pts)
                    row[stage + "Ends"] = [
                        dict(
                            mark=i + 1,
                            **line_stats(frozen["humanSourcePixels"][i], lines[j]["points"], gsd),
                        )
                        for i, j in matches
                    ]
                    outside.append([lines[j] for i, j in matches])
        if q[0] != q[1]:
            raise ValueError("Local two-check budget changed")
        if outside:
            if row["beforeEnds"] != row["afterEnds"] or len(row["afterEnds"]) != 4:
                raise ValueError("Greenville endpoint regression")
        output.append(row)
    atomic_json(
        OUT / "human-edits.json",
        dict(
            signature=latest,
            roofs=len(output),
            totals=total(output, VARIANTS),
            roofsCompared=output,
        ),
    )
    source = read(EXAMPLE / "source.json")
    old = read(PREVIOUS / "255a.json")
    s = read(Path("data/scenes") / source["scene"]["id"] / "latest.json")
    o = next(r for r in s["objects"] if r["id"] == source["object"]["id"])
    photo = network.read_source(Path("data/scenes") / s["id"], s)
    roof = Polygon(o["ring"])
    g = network.grid(s)[1]
    packet = REVIEWS / s["id"] / (o["id"] + ".json")
    _, seams, _, _ = read_review(packet, s, o, roof)
    if (
        checksum(packet) != old["assistedReferenceSha256"]
        or s["image_sha256"] != old["sourceSha256"]
    ):
        raise ValueError("Manchester reference changed")
    target = [(np.array(r["points"]) * g).tolist() for r in seams]
    index = next(i for i, r in enumerate(seams) if r["id"] == "middle-west-return")
    trace = base.scene_prediction(
        s, o, photo, detail_cache=HISTORY / "imagery", review_selection=True
    )
    drawing = compose(s, o, photo, trace)
    if trace.get("detailImagery") != old["detail"]:
        raise ValueError("Registered finer aerial changed")
    lines = sum(marks(drawing["lines"], trace), [])
    pair = dict(line_match_pairs(target, [(np.array(r["points"]) * g).tolist() for r in lines]))
    after = line_stats(seams[index]["points"], lines[pair[index]]["points"], g)
    if after != old["after"]["middleWest"]:
        raise ValueError("Middle-west fitted ends changed")
    atomic_json(
        OUT / "manchester.json",
        dict(
            signature=latest,
            referenceType=old["referenceType"],
            sourceSha256=s["image_sha256"],
            gapBefore=old["after"]["middleWest"],
            gapAfter=after,
            matchedSeams=len(pair),
            firstTwo=drawing["reviewQueue"],
        ),
    )


def verify_reference_sources():
    if reference_sources() != read(PREVIOUS / "heldout.json")["referenceSources"]:
        raise ValueError(
            "The registered v5 aerial, height survey or original footprint source changed"
        )
    receipts = {}
    for manifest, folder in (
        (SWISS, WORK / "confirmation-bern"),
        (SEALED_SWISS, WORK / "verification-bern"),
    ):
        registry = read(manifest)
        receipt = read(folder / "survey-partitions.json")
        if (
            checksum(folder / "bern.citygml.zip") != receipt["source"]
            or receipt["source"] != registry["buildings"]["sha256"]
        ):
            raise ValueError("Unregistered Swiss survey archive")
        actual = {key: checksum(folder / (key + ".roofs.json")) for key in registry["tiles"]}
        if actual != receipt["partitions"]:
            raise ValueError("Unregistered physical roof faces")
        receipts[manifest.name] = receipt
    for registry in (LINZ, SEALED_LINZ):
        if checksum(registry.with_suffix(".geojson.gz")) != read(registry)["footprintsSha256"]:
            raise ValueError("Unregistered Christchurch footprints")
    return receipts


def collect():
    ids = set()
    sets = {}
    nzt = []
    sw = []
    all_rows = []
    latest = signature()
    confirmation = {k for k, _ in batches("confirmation")}
    west = set(read(WEST_BERN)["tiles"])
    groups = (
        "establishedBern",
        "establishedChristchurch",
        "earlierEastBern",
        "earlierWestBern",
        "earlierChristchurch",
        "newBern",
        "newChristchurch",
        "sealedBern",
        "sealedChristchurch",
    )
    sets = {k: [] for k in groups}
    for key, region in (
        batches("heldout") + batches("confirmation") + fresh_jobs() + fresh_jobs(True)
    ):
        r = read(WORK / (key + "-" + region + "-results.json"))
        if r["signature"] != latest:
            raise ValueError("Mixed release")
        if region == "sealed-bern":
            group = "sealedBern"
        elif region == "sealed-nz":
            group = "sealedChristchurch"
        elif region == "new-bern":
            group = "newBern"
        elif region == "new-nz":
            group = "newChristchurch"
        elif region == "bern":
            group = (
                "earlierWestBern"
                if key in west
                else "earlierEastBern"
                if key in confirmation
                else "establishedBern"
            )
        elif region == "fresh":
            group = "earlierChristchurch"
        else:
            group = "establishedChristchurch"
        for row in r["roofs"]:
            if row["building"] in ids:
                raise ValueError("Duplicate physical building")
            ids.add(row["building"])
            all_rows.append(dict(cohort=group, **row))
        sets[group].extend(r["roofs"])
        (sw if region == "bern" else nzt).extend(r["targets"])
    if len(nzt) != 3 or sum(r["earlier"] is not None and r["before"] is None for r in sw) != 14:
        raise ValueError("Changed prior regression set")
    sets["allPreviouslyHeldOut"] = sum((sets[k] for k in groups[:5]), [])
    sets["allNew"] = sets["newBern"] + sets["newChristchurch"]
    sets["finalVerification"] = sets["sealedBern"] + sets["sealedChristchurch"]
    sets["allHeldOut"] = all_rows
    report = {
        k: dict(
            roofs=len(rs),
            marked=sum(r["marked"] for r in rs),
            totals=total(rs, VARIANTS),
            gained=sum(len(r["gained"]) for r in rs),
            lost=sum(len(r["lost"]) for r in rs),
            eaveEnds={
                stage: {
                    m: sum(r["eaveEnds"][stage][m] for r in rs)
                    for m in ("referenceTips", "onMatchedBranches", "reachingCorrectEave")
                }
                for stage in ("before", "after")
            },
        )
        for k, rs in sets.items()
    }
    for row in report.values():
        for data in row["totals"].values():
            for key in ("markedM", "matchedM", "drawnM", "supportedDrawnM"):
                data[key] = round(data[key], 4)
    detail = OUT / "heldout-roofs.json.gz"
    detail.write_bytes(gzip.compress(json.dumps(all_rows, separators=(",", ":")).encode(), mtime=0))
    atomic_json(
        OUT / "heldout.json",
        dict(
            signature=latest,
            previousSourceReportSha256=checksum(PREVIOUS / "heldout.json"),
            releaseDecision=dict(
                default=base.model_identity()["version"],
                candidate=latest["after"]["version"],
                availability="Optional two-check ranking in the scene reviewer",
                evidence="The final verification sample has more missed valleys with the candidate.",
            ),
            verifiedSwissSurveyPartitions=verify_reference_sources(),
            newSwissManifestSha256=checksum(SWISS),
            newChristchurchManifestSha256=checksum(LINZ),
            verificationSwissManifestSha256=checksum(SEALED_SWISS),
            verificationNZManifestSha256=checksum(SEALED_LINZ),
            perRoofSha256=checksum(detail),
            groups=report,
        ),
    )
    atomic_json(OUT / "target-branches.json", dict(bern=sw, christchurch=nzt))

    for k, r in report.items():
        print(
            k,
            r["roofs"],
            [
                (
                    round(r["totals"][v]["matchedM"], 2),
                    r["totals"][v]["missed"],
                    r["totals"][v]["confirmedFalsePositives"],
                )
                for v in ("beforeTwo", "afterTwo")
            ],
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("known", "new", "sealed", "all", "local", "collect"))
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "local":
        local()
    elif args.stage == "collect":
        collect()
    else:
        known = batches("heldout") + batches("confirmation")
        if args.stage == "all":
            jobs = known + fresh_jobs() + fresh_jobs(True)

            def file_size(job):
                key, region = job
                path = (
                    (WORK / (key + "-snapshot.json"))
                    if region.startswith(("sealed-", "new-"))
                    else (OLD / (key + "-" + region + ".json"))
                )
                return path.stat().st_size

            jobs = sorted(jobs, key=file_size, reverse=True)
        else:
            jobs = known if args.stage == "known" else fresh_jobs(args.stage == "sealed")
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(score, jobs))
