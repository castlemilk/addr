"""Select corner-valley additions using the registered geographic validation split alone."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import roof_valley_network as optical
from .. import valley_branches as branch
from ..scene_training import atomic_json
from .continuity_cases import cases
from .evaluate_roof_crests import read
from .fit_valley_network import CUTS, REPORT, STATES, WORK, case_keys, validation_counts
from .prepare_direct_valleys import digest
from .prepare_roof_crests import jobs


def returns(photo, roof, g):
    if roof.geom_type != "Polygon" or not roof.is_valid or roof.is_empty or not 0.04 <= g <= 0.32:
        return branch.EMPTY, np.empty(0), np.empty(0, bool)
    if not len(branch._outline(roof, g)[1]):
        return branch.EMPTY, np.empty(0), np.empty(0, bool)
    lines, x, _ = branch.generate(photo, roof, g)
    if not len(lines):
        return branch.EMPTY, np.empty(0), np.empty(0, bool)
    # Columns 3/5 are distance and direction at the receiving corner;
    # 12/13 measure the fraction explained by a photographed seam and a roof-plane intersection.
    keep = (x[:, 3] < 0.02) & (x[:, 5] > 0.84) & (x[:, 12] > 0.30) & (x[:, 13] > 0.35)
    return (
        lines[keep],
        branch.probabilities(x[keep], branch.checkpoint()[0]) if keep.any() else np.empty(0),
        branch.structural_evidence(x[keep]),
    )


def area(job):
    cv2.setNumThreads(1)
    out = np.zeros((2, len(CUTS), len(STATES)))
    ids = []
    for uid, photo, roof, g, refs, clas in cases(job):
        ids.append(uid)
        pts, scores, strict = returns(photo, roof, g)
        if not len(pts):
            continue
        previous = optical.predict(photo, roof, g)
        base = {
            **previous,
            "lines": [r for r in previous["lines"] if r["source"] != "opticalValleyNet"],
        }
        for i, (layer, p, s, n) in enumerate(
            ((base, pts[strict], scores[strict], 2), (previous["reviewCrests"], pts, scores, 3))
        ):
            proposed = optical.additions(p, s, layer, g, CUTS[0], n)
            if not proposed:
                continue
            cache = {}
            before = validation_counts(layer["lines"], refs, g, clas, cache)
            for k, row in enumerate(proposed):
                diff = (
                    validation_counts(layer["lines"] + proposed[: k + 1], refs, g, clas, cache)
                    - before
                )
                included = (CUTS <= row["score"]) & (
                    CUTS > (proposed[k + 1]["score"] if k + 1 < len(proposed) else -1)
                )
                out[i, included] += diff
    print(job[0], len(ids), flush=True)
    return out, case_keys(job, ids)


def main():
    with ProcessPoolExecutor(6) as pool:
        areas = list(pool.map(area, jobs("validation")))
    ids = sorted(k for _, keys in areas for k in keys)
    dev = read(WORK / "dev-ids.json")
    if (
        set(ids) != set(map(tuple, dev["validation"]))
        or len(set(ids)) != len(ids)
        or set(ids) & set(map(tuple, dev["train"]))
    ):
        raise ValueError("Mismatched calibration roofs")
    diffs = sum(a for a, _ in areas)
    limits = []
    for i, (fraction, maxerrors, unknowns) in enumerate(
        ((0.72, 0.009, 0.015), (0.53, 0.036, 0.04))
    ):
        votes = []
        for t, (hits, wrong, drawn, metres) in zip(CUTS, diffs[i], strict=True):
            if (
                hits >= 3
                and hits >= fraction * (hits + wrong)
                and wrong <= maxerrors * len(ids)
                and drawn - hits - wrong <= unknowns * len(ids)
                and metres > 0
                and (not i or t <= limits[0])
            ):
                votes.append((hits, -wrong, t))
        limits.append(float(max(votes)[-1]) if votes else (limits[0] if i else 1.01))
    card = dict(
        version=optical.VERSION,
        opticalRegistrationSha256=digest(optical.REGISTRATION),
        branchCheckpointSha256=branch.checkpoint()[1],
        sourceSha256=digest(__file__),
        automatic=limits[0],
        review=limits[1],
        validation=dict(
            roofs=len(ids),
            areas=jobs("validation"),
            fields=STATES,
            cuts=CUTS.tolist(),
            differences=diffs.round(5).tolist(),
        ),
    )
    REPORT.mkdir(parents=True, exist_ok=True)
    atomic_json(REPORT / "corner-experiment.json", card)
    print(
        "Chosen",
        [(t, diffs[i, list(CUTS).index(t)].tolist()) for i, t in enumerate(limits)],
        flush=True,
    )


if __name__ == "__main__":
    main()
