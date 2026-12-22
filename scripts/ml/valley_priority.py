"""Choose two branches to inspect when a reviewer opens a roof with a saved geometric estimate."""

import numpy as np
from shapely.geometry import LineString

from . import fold_retrace as base
from . import fold_valleys, valley_branches


def optical_overlap(query, pool, gsd):
    if not len(pool):
        return np.zeros((len(query), 0))
    lengths, _, _ = base._directions(pool)
    size, axes, normals = base._directions(query)
    delta = pool[None] - query[:, None, :1]
    gap = abs((delta * normals[:, None, None]).sum(axis=3)).mean(axis=2) * gsd
    along = (delta * axes[:, None, None]).sum(axis=3)
    shared = np.maximum(
        0, np.minimum(along.max(axis=2), size[:, None]) - np.maximum(along.min(axis=2), 0)
    )
    agreement = abs(((pool[:, 1] - pool[:, 0])[None] * axes[:, None]).sum(axis=2)) / np.maximum(
        lengths, 1e-6
    )
    return np.exp(-gap / 0.65) * agreement**15 * shared / np.maximum(size[:, None], 1e-6)


def old_pool(roof, gsd, prior, typed, detected):
    pool = []
    interior = roof.buffer(0.02 / gsd)
    for line in [*(r["points"] for r in prior), *detected]:
        p = np.asarray(line)
        if (
            np.linalg.norm(p[1] - p[0]) * gsd >= 1.7
            and interior.covers(LineString(p))
            and not base._redundant(p, typed, gsd)
            and not base._redundant(p, pool, gsd)
        ):
            pool.append(p)
    return np.asarray(pool).reshape(-1, 2, 2)


def survey_checks(photo, roof, gsd, prior, drawing, trace):
    if trace["status"] == "outside_training_range" or not trace.get("branchCandidateCount"):
        return []
    typed = [np.asarray(r["points"]) for r in drawing if r["kind"] == "valley"]
    fresh = [
        r for r in trace["visibleSeams"] if r.get("source") in ("pairedReturn", "repeatedReturn")
    ]
    checks = []
    for row in sorted(fresh, key=lambda r: -r["score"]):
        p = np.asarray(row["points"])
        if not base._redundant(p, typed + [np.asarray(c["points"]) for c in checks], gsd):
            checks.append(row)
        if len(checks) == 2:
            return checks
    detected, x, _ = fold_valleys.candidates(photo, roof, gsd)
    if not len(detected):
        return checks
    pool = old_pool(roof, gsd, prior, typed, detected)
    if not len(pool):
        return checks
    survey = base.probabilities(
        fold_valleys.features(photo, roof, gsd, detected, x), fold_valleys.checkpoint()[0]
    )[:, 1]
    weights = (optical_overlap(pool, detected, gsd) * survey).max(axis=1)
    rest = valley_branches.select(
        pool,
        weights,
        gsd,
        existing=[r["points"] for r in checks],
        minimum=0.001,
        limit=2 - len(checks),
    )
    for ix in rest:
        checks.append(
            dict(
                id=f"priority-valley-{ix}",
                possibleKind="valley",
                source="surveyRanking",
                points=pool[ix].tolist(),
                score=round(float(weights[ix]), 5),
            )
        )
    return checks


def next_checks(photo, roof, gsd, prior, drawing, trace):
    if trace.get("endpointReview"):
        from . import valley_check_selection, valley_endpoints

        raw = valley_endpoints.measured_trace(trace)
        previous = survey_checks(photo, roof, gsd, prior, drawing, raw)
        current = junction_checks(previous, drawing, raw, gsd)
        selector = valley_check_selection
        if trace.get("reviewCheckpointSha256"):
            from . import valley_review_model

            selector = valley_review_model
        chosen = selector.select(current, previous, raw, photo, roof, gsd, drawing)
        if trace.get("reviewCheckpointSha256"):
            return valley_endpoints.fit_review_checks(chosen, trace, photo, roof, gsd)
        return valley_endpoints.apply_to_checks(chosen, trace, gsd)
    previous = survey_checks(photo, roof, gsd, prior, drawing, trace)
    return junction_checks(previous, drawing, trace, gsd)


def junction_checks(previous, drawing, trace, gsd):
    measured = trace.get("junctionChecks")
    if not measured or not previous:
        return previous
    # A repeated, two-sided ridge endpoint is more specific than a single diagonal.
    # Retain the previous confirmed optical families ahead of unpaired ranked candidates.
    family = [r for r in measured if r["source"] == "ridgeEndReturn"]
    paired = [r for r in previous if r["source"] in ("pairedReturn", "repeatedReturn")]
    # A check already measured in registered finer pixels keeps its place ahead of
    # candidates ranked solely on the coarser native image.
    fine = np.asarray(
        [r["points"] for r in trace["visibleSeams"] if r.get("source") == "finerAerial"]
    ).reshape(-1, 2, 2)
    cross_scale = [
        r
        for r in previous
        if len(fine) and valley_branches._alignment(np.asarray([r["points"]]), fine, gsd)[0] >= 0.65
    ]
    protected = [
        r
        for r in previous
        if r["source"] == "surveyRanking" and r["score"] >= trace["retainSurveyScore"]
    ]
    ranked = [r for r in measured if r["source"] == "junctionRanking"]
    occupied = [np.asarray(r["points"]) for r in drawing if r["kind"] == "valley"]
    checks = []
    for row in (*family, *paired, *cross_scale, *protected, *ranked, *previous):
        line = np.asarray(row["points"])
        if base._redundant(line, occupied, gsd) or any(
            base._redundant(p, [line], gsd) for p in occupied
        ):
            continue
        checks.append(row)
        occupied.append(line)
        if len(checks) == len(previous):
            break
    # A long replacement can overlap both old checks or a shorter typed fragment.
    # Restore the original pair if two distinct replacements cannot fill its slots.
    return checks if len(checks) == len(previous) else previous
