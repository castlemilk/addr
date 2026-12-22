"""Identify visually parallel drawings and locate the remaining gaps on the confirmation roofs."""

from collections import Counter

import numpy as np

from .. import roof_crest_sections as sections
from .. import roof_surface_parallel_review as review
from ..scene_training import atomic_json
from . import check_crest_sections as confirmation
from . import evaluate_topology_crests as run


def nearby_pairs(uid, layer, ds):
    _, _, g, bounds, _ = ds.inputs(uid)
    early = run.old.ev.bench.raw.points(uid, bounds, g, register=ds.EARLY)
    late = run.old.ev.bench.later.points(
        uid, bounds, g, register=ds.TEST_LATE if ds is run.old.ev.data else ds.LATE
    )
    lines = {r["id"]: np.array(r["points"]) * g for r in layer["lines"]}
    pairs = []
    for flag in review.inspect(layer, early, g):
        prior, added = flag["lines"]
        pairs.append(
            dict(
                building=uid,
                prior=prior,
                added=added,
                separationM=flag["gapM"],
                overlapM=flag["overlapM"],
                neighbours=flag["attachedLines"],
                priorSections=[flag["priorEvidence"], sections.check(late, lines[prior])],
                addedSections=[flag["newEvidence"], sections.check(late, lines[added])],
            )
        )
    return pairs


def missing(uid, row):
    ds = confirmation.panel
    ref = confirmation.references()[uid]
    g = ref["g"]
    refs = np.asarray(ref["refs"]["ridge"]) * g
    layer = confirmation.layers(uid)["v27.1"]["automatic"]
    drawn = [np.asarray(r["points"]) * g for r in layer["lines"] if r["kind"] == "ridge"]
    matched = {
        i
        for i, _ in run.old.ev.bench.scoring.line_match_pairs(
            refs.tolist(), [q.tolist() for q in drawn]
        )
    }
    items = []
    for i, p in enumerate(refs):
        if i in matched:
            continue
        coverage = run.old.ev.bench.coverage([p], drawn)["human"]
        items.append(
            dict(
                reference=i,
                lengthM=round(coverage["totalM"], 3),
                coveredM=round(coverage["matchedM"], 3),
            )
        )
    if len(items) != row["automatic"]["v27.1"]["ridgeMissed"]:
        raise ValueError(f"Missed ridge count differs for {uid}")
    return dict(building=uid, stratum=ds.roster()[1][uid]["stratum"], missed=items)


def missing_candidate_evidence(uid):
    _, roof, g, bounds, _ = confirmation.panel.inputs(uid)
    xyz = run.old.ev.bench.raw.points(uid, bounds, g, register=confirmation.panel.EARLY)
    surface = sections.parent.surface
    bearings = surface.bearings(np.asarray(roof.simplify(0.32 / g).exterior.coords) * g)
    tracks = surface.tracks(surface.Planes(xyz), roof, g)
    refs = np.asarray(confirmation.references()[uid]["refs"]["ridge"]) * g
    measured = []
    for p in refs:
        direction, length = surface.unit(p)
        delta = np.rad2deg(np.arccos(np.clip(np.max(abs(np.array(bearings) @ direction)), 0, 1)))
        measured.append(
            dict(
                lengthM=round(length, 3),
                nearestSearchAxisDegrees=round(float(delta), 2),
                earlierSections=sections.check(xyz, p),
            )
        )
    return dict(
        building=uid, earlierReturns=len(xyz), rawCandidates=len(tracks), referenceChecks=measured
    )


def audit():
    rows = run.saved(confirmation.ROWS)
    pairs = []
    missed = []
    for row in rows:
        uid = row["id"]
        new = row["group"] == "confirmation"
        if row["automatic"]["added"]:
            pairs.extend(
                nearby_pairs(
                    uid,
                    confirmation.layers(uid)["v27.1"]["automatic"],
                    confirmation.panel if new else run.inputs_for(uid),
                )
            )
        if new and row["automatic"]["v27.1"]["ridgeMissed"]:
            missed.append(missing(uid, row))
    by_group = Counter()
    for row in missed:
        by_group[row["stratum"]] += len(row["missed"])
    counts = Counter()
    for row in missed:
        for ref in row["missed"]:
            frac = ref["coveredM"] / ref["lengthM"]
            counts[
                "less_than_10_percent"
                if frac < 0.10
                else "at_least_90_percent"
                if frac >= 0.9
                else "partial"
            ] += 1
    data = dict(
        largestOffsetMiss=missing_candidate_evidence("2045246"),
        parallelPairs=pairs,
        confirmedMissesByFootprint=dict(by_group),
        missedRidgeCoverage=dict(counts),
        missed=missed,
    )
    atomic_json(run.OUT / "case-audit.json", data)
    return data


if __name__ == "__main__":
    audit()
