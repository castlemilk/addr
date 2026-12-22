"""Post-score attribution. Human geometry only bounds what a translation could recover.
No shifts from this diagnostic are applied to inputs, training, displayed photos or final predictions.
"""

import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from .reserve_roof_context import OUT, WORK, digest, read, seal


def bounds(p, y, g, limit=0.35):
    # Every point projected on a unit vector has movement <= its Euclidean movement.
    # Hence the span of a projection cannot change by more than twice the gap tolerance.
    a = np.linspace(0, np.pi, 180, endpoint=False)
    axes = np.stack([np.cos(a), np.sin(a)])
    s = np.array(p.exterior.coords) @ axes * g
    ref = np.array(y.exterior.coords) @ axes * g
    discrepancy = np.abs(np.ptp(s, axis=0) - np.ptp(ref, axis=0))
    j = int(np.argmax(discrepancy))
    result = dict(
        spanDifferenceM=round(float(discrepancy[j]), 5),
        axisDeg=j,
        lowerBoundM=round(float(discrepancy[j]) / 2, 5),
    )
    if discrepancy[j] > 2 * (limit + 0.00005):
        return dict(result, kind="different span")
    # Restrict the 2 cm diagnostic grid to translations consistent with all sampled extrema.
    offset = np.stack([ref.min(0) - s.min(0), ref.max(0) - s.max(0)])
    lo = offset.max(0) - limit - 0.00005
    hi = offset.min(0) + limit + 0.00005
    xs, ys = [np.arange(np.ceil(lo[i] * 50), np.floor(hi[i] * 50) + 1) / 50 for i in [0, 90]]
    pts = np.array(np.meshgrid(xs, ys)).reshape(2, -1).T
    proj = pts @ axes
    usable = pts[((proj >= lo) & (proj <= hi)).all(axis=1)]
    best = None
    for dx, dy in usable:
        q = translate(p, xoff=dx / g, yoff=dy / g)
        gap = round(q.hausdorff_distance(y) * g, 4)
        if gap <= limit and (best is None or gap < best["gapM"]):
            best = dict(
                dx=float(dx),
                dy=float(dy),
                gapM=gap,
                iou=round(q.intersection(y).area / q.union(y).area, 6),
            )
    return dict(result, kind="translation fits" if best else "unresolved", diagnostic=best)


def main():
    from collections import Counter

    from .assess_roof_context import ITEMS
    from .windows_roof_context import WINDOWS

    active = {
        r["id"]: r
        for r in read(ITEMS)
        if r["group"] == "edited" and r["values"]["before"]["maxM"] > 0.35
    }
    scales = {r["id"]: r["g"] for r in read(WINDOWS)}
    options = {r["id"]: r["options"] for r in read(WORK / "score-assembly.json")["rows"]}
    diag = {}
    for k, r in active.items():
        y = Polygon(*r["truth"])
        g = scales[k]
        row = bounds(Polygon(*r["drawings"]["before"]), y, g)
        # Also check the strongest possible option among all shapes as an upper bound.
        by_option = [bounds(Polygon(*s["shape"]), y, g) for s in options[k]]
        row.update(
            options=len(by_option),
            allWrongSpan=all(z["kind"] == "different span" for z in by_option),
            anyOptionFits=any(z["kind"] == "translation fits" for z in by_option),
        )
        diag[k] = row
    counts = dict(Counter(v["kind"] for v in diag.values()))
    summary = dict(
        counts=counts,
        allWrongSpan=sum(v["allWrongSpan"] for v in diag.values()),
        anyOptionFits=sum(v["anyOptionFits"] for v in diag.values()),
        options=sum(z["options"] for z in diag.values()),
    )
    seal(
        OUT / "alignment-limits.json",
        dict(
            items=digest(ITEMS), role="diagnostic only, after grading", summary=summary, rows=diag
        ),
    )
    print(summary)
    print("Translation fits", [k for k, x in diag.items() if x["kind"] == "translation fits"])


if __name__ == "__main__":
    main()
