"""Score already-frozen independent cover detections separately from the clipped footprint.

Use one-to-one correspondence. Unverified covers outside the requested
footprint remain observations even when they match an archived component.
"""

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely import Polygon

from ..surface_roles import iou
from . import assess_surface_roles as assessment
from .reserve_surface_roles import OUT, confirm, read, seal

STATS = OUT / "detections.json"


def match(truth, regions):
    if not truth or not regions:
        return []
    x = np.array([[iou(b, g) for _, g in regions] for b in truth])
    a, c = linear_sum_assignment((x >= 0.5) * (min(x.shape) + 1.0) + x, maximize=True)
    return [
        dict(label=int(i), mask=regions[j][0], overlap=round(float(x[i, j]), 4))
        for i, j in zip(a, c, strict=True)
        if x[i, j] >= 0.5
    ]


def audit():
    fit = assessment.fit
    confirm(read(fit.LOCK)["files"])
    archive = read(fit.RESULT)["archive"]
    rows = read(assessment.REF)["rows"]
    output = {}
    for mode in ("first", "inside", "scoped", "all"):
        counts = Counter()
        detail = {}
        for r in rows:
            k = r["id"]
            truth = [Polygon(pts) for pts in r["parts"][1:]]
            masks = archive[k]["first" if mode == "first" else "scoped"]["layers"][1:]
            selected = []
            for j, t in enumerate(masks, 1):
                if (
                    mode == "all"
                    or (mode == "inside" and t["inside"] > 0.55)
                    or (
                        mode in ("first", "scoped")
                        and t["affiliation"] in ("attached", "outside cover")
                    )
                ):
                    selected.append((j, Polygon(*t["shape"])))
            matches = match(truth, selected)
            counts.update(
                expected=len(truth),
                detected=len(selected),
                matches=len(matches),
                misses=len(truth) - len(matches),
                unmatched=len(selected) - len(matches),
            )
            detail[k] = dict(n=len(truth), indices=[v[0] for v in selected], matches=matches)
        output[mode] = dict(summary=dict(counts), detail=detail)
    return output


if __name__ == "__main__":
    results = audit()
    seal(STATS, results)
    for name, row in results.items():
        print(name, row["summary"])
