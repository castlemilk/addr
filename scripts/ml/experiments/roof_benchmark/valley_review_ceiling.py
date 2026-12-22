"""Replay the fixed validation split and locate the first recoverable stage of each valley miss."""

import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shapely

from ... import valley_endpoints, valley_review_model
from ...evaluate_valley_review import OUT, eave_arrivals, pixel_references, signature
from ...reference_agreement import LINE_ANGLE_DEG, LINE_DISTANCE_M
from ...scene_training import atomic_json
from ...training.train_valley_endpoints import labeled_roofs
from ...training.train_valley_review import archive, prepared
from ...training.valley_endpoint_cases import source_digest
from .reviews import line_match_pairs


def raw_strips(photo, roof, gsd):
    detected, _, _, _, context = valley_review_model.measurements(photo, roof, gsd)
    return np.concatenate((detected[0], context[0]))


def support_by_fragments(reference, raw):
    """Use the registered length tolerances, counting overlapping evidence once."""
    if not raw:
        return "lessThanHalfSupported"
    target = shapely.LineString(reference)
    if target.length == 0:
        raise ValueError("Zero-length registered valley")
    axis = np.diff(reference, axis=0)[0] / target.length
    segments = np.asarray(raw)
    vectors = segments[:, 1] - segments[:, 0]
    norms = np.linalg.norm(vectors, axis=1)
    aligned = np.abs(vectors @ axis) >= np.cos(np.deg2rad(LINE_ANGLE_DEG)) * norms
    shapes = shapely.linestrings(segments[aligned & (norms > 0)])
    shapes = shapes[shapely.distance(shapes, target) <= LINE_DISTANCE_M]
    if len(shapes):
        covered = shapely.intersection(
            target, shapely.buffer(shapes, LINE_DISTANCE_M, cap_style="flat")
        )
        if shapely.length(covered).max() >= 0.5 * target.length:
            return "singleStripCoversHalfButFailsBranchMatch"
        if shapely.length(shapely.union_all(covered)) >= 0.5 * target.length:
            return "multipleStripsTogetherCoverHalf"
    return "lessThanHalfSupported"


def tip_errors(targets, lines, pairs, roof, gsd):
    result = Counter(eave_arrivals(targets, lines, pairs, roof.boundary, gsd))
    short_distances = []
    for reference_index, line_index in pairs:
        target = targets[reference_index]
        predicted = np.asarray(lines[line_index]["points"])
        if (
            np.linalg.norm(target - predicted[::-1], axis=1).sum()
            < np.linalg.norm(target - predicted, axis=1).sum()
        ):
            predicted = predicted[::-1]
        at_edge = shapely.distance(roof.boundary, shapely.points(target)) * gsd <= 0.20
        predicted_gap = shapely.distance(roof.boundary, shapely.points(predicted)) * gsd
        for end in np.flatnonzero(at_edge):
            error = (target[end] - predicted[end]) * gsd
            if np.linalg.norm(error) <= 0.35 and predicted_gap[end] <= 0.15:
                continue
            axis = target[end] - target[1 - end]
            axis /= np.linalg.norm(axis)
            along = float(error @ axis)
            sideways = abs(error[0] * axis[1] - error[1] * axis[0])
            if along > 0.35:
                result["endsShorterThanReference"] += 1
                result["shortAndLaterallyAligned"] += int(sideways <= 0.35)
                short_distances.append(along)
            elif along < -0.35:
                result["endsBeyondReference"] += 1
            else:
                result["otherLandingErrors"] += 1
    counted = sum(
        result[k] for k in ("endsShorterThanReference", "endsBeyondReference", "otherLandingErrors")
    )
    assert counted == result["onMatchedBranches"] - result["reachingCorrectEave"]
    return result, short_distances


def replay(task):
    job, records = task
    archived = archive(*job)
    result = Counter()
    ends = Counter()
    short = []
    seen = set()
    for ident, image, roof, gsd, refs, world, _ in labeled_roofs(job):
        assert records[ident]["marked"] == len(refs)
        seen.add(ident)
        result["roofs"] += 1
        if not refs:
            continue
        result["roofsWithMarkedValleys"] += 1
        result["markedValleys"] += len(refs)
        snap = archived[ident]
        trace = snap["trace"]
        fitted = valley_endpoints.refine(trace, image, roof, gsd)
        typed = [r for r in fitted["lines"] if r["kind"] == "valley"]
        ballot = valley_review_model.compile_roof(
            snap["shortlist"], snap["previousSurvey"], trace, image, roof, gsd, trace["lines"]
        )
        rec = records[ident]
        assert (ballot is None) == (rec["size"] == 0)
        if ballot is None:
            selected = valley_endpoints.apply_to_checks(snap["shortlist"], fitted, gsd)
            all_eligible = [*typed, *selected]
        else:
            rows, choices, incumbent, features = ballot
            assert (
                len(features) == rec["size"]
                and [list(o) for o in choices] == rec["options"]
                and list(incumbent) == rec["incumbent"]
            )
            selected = valley_endpoints.apply_to_checks([rows[k] for k in incumbent], fitted, gsd)
            all_fits = valley_endpoints.fit_review_checks(rows, fitted, image, roof, gsd)
            eligible_indices = sorted({k for choice in choices for k in choice})
            all_eligible = typed + [all_fits[k] for k in eligible_indices]
        selected = [*typed, *selected]
        pairs = line_match_pairs(refs, world([r["points"] for r in selected]).tolist())
        if ballot is None:
            best = best_with_fp_budget = len(pairs)
        else:
            scores = np.asarray(rec["scores"])
            baseline = scores[rec["options"].index(rec["incumbent"])]
            assert len(pairs) == baseline[0]
            best = int(scores[:, 0].max())
            best_with_fp_budget = int(scores[scores[:, 1] <= baseline[1], 0].max())
        actual = len(pairs)
        coords = world([r["points"] for r in all_eligible]).tolist()
        missing = [ref for ref in refs if not line_match_pairs([ref], coords)]
        eligible = len(refs) - len(missing)
        assert actual <= best_with_fp_budget <= best <= eligible
        result["matchedV5"] += actual
        result["recoverableByRanking"] += best - actual
        result["rankingGainsWithNoExtraConfirmedErrors"] += best_with_fp_budget - actual
        result["competitionOrOneToOneLimit"] += eligible - best
        if missing:
            raw = world(raw_strips(image, roof, gsd)).tolist()
            for ref in missing:
                if line_match_pairs([ref], raw):
                    result["opticalMatchOutsideEligiblePool"] += 1
                else:
                    result["noEligibleOrOpticalMatch"] += 1
                    result[support_by_fragments(ref, raw)] += 1
        deltas, distances = tip_errors(pixel_references(refs, world), selected, pairs, roof, gsd)
        ends.update(deltas)
        short.extend(distances)
    assert seen == set(records) == set(archived)
    print("scored", job[0], result["roofs"], flush=True)
    return job, result, ends, short


def summarize(tasks):
    totals = Counter()
    ends = Counter()
    short = []
    for counts, arrivals, errors in tasks:
        totals.update(counts)
        ends.update(arrivals)
        short.extend(errors)
    assert totals["markedValleys"] == sum(
        totals[k]
        for k in (
            "matchedV5",
            "recoverableByRanking",
            "competitionOrOneToOneLimit",
            "opticalMatchOutsideEligiblePool",
            "noEligibleOrOpticalMatch",
        )
    )
    assert totals["noEligibleOrOpticalMatch"] == sum(
        totals[k]
        for k in (
            "singleStripCoversHalfButFailsBranchMatch",
            "multipleStripsTogetherCoverHalf",
            "lessThanHalfSupported",
        )
    )
    assert ends["endsShorterThanReference"] == len(short)
    stage_keys = (
        "roofs",
        "roofsWithMarkedValleys",
        "markedValleys",
        "matchedV5",
        "recoverableByRanking",
        "rankingGainsWithNoExtraConfirmedErrors",
        "competitionOrOneToOneLimit",
        "opticalMatchOutsideEligiblePool",
        "noEligibleOrOpticalMatch",
        "singleStripCoversHalfButFailsBranchMatch",
        "multipleStripsTogetherCoverHalf",
        "lessThanHalfSupported",
    )
    tip_keys = (
        "referenceTips",
        "onMatchedBranches",
        "reachingCorrectEave",
        "endsShorterThanReference",
        "shortAndLaterallyAligned",
        "endsBeyondReference",
        "otherLandingErrors",
    )
    return {
        **{key: totals[key] for key in stage_keys},
        "eaveTips": {
            **{key: ends[key] for key in tip_keys},
            "medianShortfallM": round(float(np.median(short)), 3) if short else None,
        },
    }


def main():
    jobs = defaultdict(dict)
    for job, record, _, _ in prepared("validation"):
        jobs[job][record["id"]] = record
    with ProcessPoolExecutor(max_workers=4) as executor:
        rows = list(executor.map(replay, jobs.items()))
    areas = {job[0]: summarize([(counts, ends, short)]) for job, counts, ends, short in rows}
    regions = {}
    for name, bern in (("Bern", True), ("Christchurch", False)):
        regions[name] = summarize(
            [(c, e, s) for job, c, e, s in rows if (job[1] == "bern") == bern]
        )
    output = {
        "split": "registered development validation, 2026-11-24 study",
        "baseline": "v5 automatic valleys plus up to two checks",
        "eligible": "automatic valleys and all lines that can appear in any feasible v6 choice, with served endpoint fitting",
        "raw": "native and fine optical detector segments plus the optical strips used to find junctions",
        "ceiling": "reference-visible, maximum simultaneous one-to-one hits per roof using the existing two review slots",
        "model": signature(),
        "sourceDigests": {job[0]: source_digest(*job) for job in jobs},
        "regions": regions,
        "areas": areas,
    }
    atomic_json(OUT / "validation-misses.json", output)
    print(json.dumps(regions, indent=2))


if __name__ == "__main__":
    main()
