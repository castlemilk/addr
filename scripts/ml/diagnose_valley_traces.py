"""Revisit the discarded measurements and prematurely ending tips identified in v5 validation."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shapely

from . import valley_endpoints as ends
from . import valley_review_model as review
from . import valley_traces as model
from .evaluate_valley_review import pixel_references
from .evaluate_valley_traces import OUT, PREVIOUS, cases, frozen
from .experiments.roof_benchmark.reviews import line_match_pairs
from .experiments.roof_benchmark.valley_review_ceiling import raw_strips, support_by_fragments
from .scene_training import atomic_json
from .training.train_valley_branches import matching
from .training.train_valley_traces import baseline
from .training.valley_endpoint_cases import batches


def oriented(target, line):
    p = np.asarray(line["points"])
    return (
        p
        if np.linalg.norm(target - p, axis=1).sum()
        <= np.linalg.norm(target - p[::-1], axis=1).sum()
        else p[::-1]
    )


def inspect(job):
    result = Counter()
    params, _ = model.checkpoint()
    for (_ident, im, roof, g, refs, world, _), snap in cases(job):
        if not refs:
            continue
        tr, checks = baseline(snap, im, roof, g)
        draw = tr["lines"]
        typed = [r for r in draw if r["kind"] == "valley"]
        old = snap["trace"]
        ballot = review.compile_roof(
            snap["shortlist"], snap["previousSurvey"], old, im, roof, g, old["lines"]
        )
        if ballot is None:
            eligible = typed + checks
        else:
            rows, choices, _, _ = ballot
            fits = ends.fit_review_checks(rows, tr, im, roof, g)
            eligible = typed + [fits[k] for k in sorted({k for opt in choices for k in opt})]
        ref = np.array(refs)
        missing = ~matching(ref, world([r["points"] for r in eligible])).any(axis=1)
        pts, src, x = model.proposals(im, roof, g, checks, draw)
        if checks:
            values = model.estimates(x, params)
            pairs, px = model.swaps(pts, x, values, checks, draw, g)
            comp = model.pair_estimates(px, params) if pairs else None
            ids = model.select(pairs, comp, values, len(checks), params["policy"])
            new = model.selected_rows(ids, pts, src, checks, values)
            offered = np.unique([j for i, j in pairs]).astype(int)
        else:
            new = []
            offered = []
        edges = ends.context(im, roof, g)
        final = model.land(typed, edges, roof, draw, g, params, params["policy"][2]) + model.land(
            new, edges, roof, draw, g, params, params["policy"][2]
        )
        hits = dict(line_match_pairs(refs, world([r["points"] for r in final]).tolist()))
        before = typed + checks
        prev = dict(line_match_pairs(refs, world([r["points"] for r in before]).tolist()))
        pxref = pixel_references(refs, world)
        for i, j in prev.items():
            t = pxref[i]
            p = oriented(t, before[j])
            for e in (0, 1):
                unit = t[e] - t[1 - e]
                unit = unit / np.linalg.norm(unit)
                if (
                    shapely.Point(t[e]).distance(roof.boundary) * g > 0.20
                    or (t[e] - p[e]) @ unit * g <= 0.35
                ):
                    continue
                result["previouslyShort"] += 1
                if i not in hits:
                    continue
                result["shortStillMatched"] += 1
                p2 = oriented(t, final[hits[i]])[e]
                if (
                    np.linalg.norm(t[e] - p2) * g <= 0.35
                    and shapely.Point(p2).distance(roof.boundary) * g <= 0.15
                ):
                    result["shortNowCorrect"] += 1
                if (t[e] - p2) @ unit * g > 0.35:
                    result["stillShort"] += 1
        if not missing.any():
            continue
        raw = world(raw_strips(im, roof, g))
        optical = matching(ref, raw).any(axis=1)
        spans = matching(ref, world(pts))
        compared = spans[:, offered].any(axis=1)
        if job[1] == "bern":
            zero = world([[[0, 0], [0, 0]]])[0, 0]
            unregistered = raw + np.array([0.5 * g, 1000 - 0.5 * g]) - zero
            unshifted = matching(ref, unregistered).any(axis=1)
        for i in np.flatnonzero(missing):
            group = "discarded" if optical[i] else support_by_fragments(ref[i], raw.tolist())
            result[group] += 1
            result[group + "InExpandedPool"] += int(spans[i].any())
            result[group + "Compared"] += int(compared[i])
            result[group + "Selected"] += int(i in hits)
            if job[1] == "bern" and group == "lessThanHalfSupported":
                result["weakWithRawMatchWithoutEaveRegistration"] += int(unshifted[i])
                result["weakOnTranslatedRoofs"] += int(
                    np.linalg.norm(zero - [0.5 * g, 1000 - 0.5 * g]) > 0.1
                )
    return job, result


def main():
    import json

    locked = frozen()
    groups = {"Bern": Counter(), "Christchurch": Counter()}
    with ProcessPoolExecutor(5) as pool:
        for (_, r), counts in pool.map(inspect, batches("validation")):
            groups["Bern" if r == "bern" else "Christchurch"].update(counts)
    old = json.loads((PREVIOUS / "validation-misses.json").read_bytes())["regions"]
    for area, r in groups.items():
        if (
            r["discarded"] != old[area]["opticalMatchOutsideEligiblePool"]
            or r["previouslyShort"] != old[area]["eaveTips"]["endsShorterThanReference"]
        ):
            raise ValueError("Target population does not reproduce")
        for k in (
            "multipleStripsTogetherCoverHalf",
            "lessThanHalfSupported",
            "singleStripCoversHalfButFailsBranchMatch",
        ):
            if r[k] != old[area][k]:
                raise ValueError("Changed optical support group")
    atomic_json(
        OUT / "development-targets.json",
        dict(
            checkpointSha256=locked["checkpointSha256"],
            groups=groups,
            scope="Development validation. Compared is before applying the replacement confidence threshold. Selected is a one-to-one final match.",
        ),
    )


if __name__ == "__main__":
    main()
