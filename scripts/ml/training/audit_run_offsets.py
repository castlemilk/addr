"""After judging, ask whether straight, parallel shifts can place corresponding corners.

This is a diagnostic only. Never read this file in training or inference. It does
not estimate the benchmark boundary score or export fitted shapes.
"""

import json
from collections import Counter

import numpy as np
from shapely import Polygon

from ..run_offsets import Ring
from .reserve_run_offsets import OUT, WORK, digest, read


def bound(p, y, scale, offsets):
    """Best lower bound across cyclic corner correspondence in either direction."""
    r = Ring.make(p, scale)
    x = np.asarray(y.exterior.coords[:-1])
    n = len(r.v)
    if len(x) != n:
        return {"reason": "count", "input": n, "reference": len(x)}
    # A common offset o on edge i leaves at least half the difference
    # between the two signed endpoint distances, whichever o is chosen.
    mappings = np.stack([np.roll(v, i, axis=0) for v in (x, x[::-1]) for i in range(n)])
    diffs = (mappings - r.v) * scale
    a = (diffs * r.n).sum(-1)
    b = (np.roll(diffs, -1, axis=1) * r.n).sum(-1)
    width = abs(a - b) * 0.5
    target = (a + b) * 0.5
    bank = np.asarray([[0.0] * n] + offsets)
    ref = np.min(np.max(width, axis=1))
    available = np.abs(target[:, None, :] - bank[None, :, :]) + width[:, None, :]
    parts = available.min(axis=1).max(axis=-1).min()
    whole = available.max(axis=-1).min()
    best = np.argmin(np.linalg.norm(diffs, axis=-1).max(axis=1))
    i = int(np.argmax(width[best]))
    reason = (
        "angle"
        if ref > 0.35
        else "positions"
        if parts > 0.35
        else "combination"
        if whole > 0.35
        else "inconclusive"
    )
    return dict(
        reason=reason,
        minParallel=round(float(ref), 5),
        minAvailable=round(float(parts), 5),
        minTogether=round(float(whole), 5),
        exampleEdge=i,
        endA=round(float(a[best, i]), 4),
        endB=round(float(b[best, i]), 4),
    )


def main():
    src = WORK / "review.json"
    if digest(src) != read(OUT / "results.json")["items"]:
        raise ValueError("Unsealed evaluation")
    rows = read(src)
    offers = read(WORK / "offers.json")["rows"]
    report = {}
    for group in ("edits", "pair", "one"):
        item = {}
        for k, z in rows.items():
            if (z["group"] != "edited" if group == "edits" else z.get("mode") != group) or z[
                "values"
            ]["final"]["maxM"] <= 0.35:
                continue
            r = offers[k]
            item[k] = bound(
                Polygon(*r["start"]),
                Polygon(*z["truth"]),
                r["g"],
                [o["offset"] for o in r["choices"]],
            )
        report[group] = {"counts": dict(Counter(t["reason"] for t in item.values())), "cases": item}
        print(group, report[group]["counts"])
    print("235", report["edits"]["cases"]["235"])
    (OUT / "limitations.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
