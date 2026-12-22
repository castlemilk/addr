"""Calibrate automatic typing on photographed seams supported by a concave eave and its inward bisector."""

import numpy as np

from .. import valley_branches as branch
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from .train_valley_branches import CACHE, fingerprint, folders


def main():
    keys = [k for k, v in folders()[0][1]["tiles"].items() if v["split"] == "val"]
    records = []
    for key in keys:
        with np.load(CACHE / ("features-" + fingerprint()[:16]) / (key + ".npz")) as bag:
            x = bag["x"]
            supported = branch.structural_evidence(x)
            prob = branch.probabilities(x, branch.checkpoint()[0])
            pts, refs = bag["points"], bag["refs"]
            for a, b, c, d in bag["ranges"]:
                ix = np.flatnonzero(supported[a:b])
                scores = prob[a:b][ix]
                p = pts[a:b][ix]
                selected = branch.select(p, scores, 1, limit=3, minimum=0.30)
                records.append((scores[selected], p[selected], refs[c:d]))
    checks = []
    for t in np.arange(0.30, 0.96, 0.025):
        n = match = 0
        for scores, p, refs in records:
            kept = p[scores >= t]
            n += len(kept)
            match += len(line_match_pairs(refs.tolist(), kept.tolist()))
        checks.append(dict(cut=round(float(t), 5), drawn=n, matched=match, unmatched=n - match))
    # Count even ambiguous unmatched drawings against the validation allowance.
    eligible = [
        r
        for r in checks
        if r["matched"] >= 8
        and r["unmatched"] <= 0.01 * len(records)
        and r["matched"] >= 0.65 * r["drawn"]
    ]
    threshold = eligible[0]["cut"] if eligible else 1.01
    policy = dict(
        checkpointSha256=branch.checkpoint()[1],
        automatic=threshold,
        maximumAutomaticPerRoof=3,
        validationRoofs=len(records),
        validationTiles=keys,
        validation=checks,
    )
    atomic_json(branch.WEIGHTS.with_name("valley-branch-selection-v3.json"), policy)
    print("Automatic threshold", threshold, eligible[:1], flush=True)


if __name__ == "__main__":
    main()
