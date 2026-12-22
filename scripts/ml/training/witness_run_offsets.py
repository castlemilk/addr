"""Escalate cuts with no check on both sides of a step. No re-ranking or special cases."""

import sys
from collections import Counter

import numpy as np
from shapely import Polygon

from ..roof_corner_anchors import spans
from . import frame_run_offsets as layer
from .reserve_run_offsets import CACHE, OUT, WORK, digest, read, seal

LIMIT = 0.35
PRED = WORK / "protected.json"
LOCK = OUT / "protected-lock.json"
REPORT = OUT / "results.json"
ITEMS = WORK / "review.json"


def support(p, g, delta, independent, connected):
    v, t, n, d = spans(p)
    o = np.asarray(delta)
    a = np.asarray(independent)
    b = np.asarray(connected)
    if not all(z.shape == (len(v),) and np.isfinite(z).all() for z in [o, a, b]):
        return "invalid offsets"
    still = (abs(o) < 1e-6) & (abs(a) <= LIMIT) & (abs(b) <= LIMIT) & (g * d >= 1.35)
    for i in np.flatnonzero(abs(o) > 1e-6):
        dot = n @ n[i]
        if not (np.any(still & (dot > 0.965)) and np.any(still & (dot < -0.965))):
            return "missing parallel support"
        if max(abs(o[i] - a[i]), abs(o[i] - b[i])) > LIMIT:
            return "different eaves"
        for j in (i - 1, (i + 1) % len(o)):
            if abs(a[j] - b[j]) > 2 * LIMIT:
                return "conflicting return"
    return ""


def review(row, answer):
    ix = answer["picks"]["final"]
    if ix is None:
        return ""
    sides = []
    for name in ("final", "independent", "connected"):
        i = answer["picks"][name]
        if i is None:
            return "missing second fit"
        sides.append(row["choices"][i]["offset"])
    return support(Polygon(*row["start"]), row["g"], *sides)


def signature():
    return {
        str(z): digest(z)
        for z in (
            layer.PRED,
            layer.LOCK,
            layer.TABLE,
            layer.baseline.engine.OFFERS,
            OUT / "witness.md",
            __file__,
            PRED,
        )
    }


def main():
    if read(layer.LOCK)["files"] != layer.signature():
        raise ValueError("Stage drift")
    bank = read(layer.baseline.engine.OFFERS)["rows"]
    results = read(layer.PRED)
    for k, r in results.items():
        reason = review(bank[k], r)
        r["picks"]["separate"] = r["picks"]["final"]
        if reason:
            r["reason"] = reason
            r["picks"]["final"] = None
            r["final"] = bank[k]["start"]
    seal(PRED, results)
    seal(LOCK, dict(files=signature()))
    print(digest(PRED), Counter(v["reason"] for v in results.values()))


def assess():
    from . import judge_run_offsets as judge

    if read(LOCK)["files"] != signature() or digest(layer.ITEMS) != read(layer.TABLE)["items"]:
        raise ValueError("Changed lock")
    output = read(PRED)
    rows = read(layer.baseline.engine.OFFERS)["rows"]
    earlier = read(layer.ITEMS)
    data, metrics = judge.evaluate(
        output, rows, read(CACHE / "canopy-items.json"), read(layer.baseline.engine.challenge.SYNTH)
    )
    for k, r in data.items():
        if earlier[k]["values"]["final"] != r["values"]["separate"]:
            raise ValueError("Lost pairing")
        r["photoReason"] = output[k]["photoReason"]
    changed = [k for k, r in data.items() if r["values"]["final"]["changed"]]
    seal(ITEMS, data)
    seal(REPORT, dict(lock=digest(LOCK), items=digest(ITEMS), stats=metrics, changed=changed))
    print(changed)
    for k in [
        "target",
        "edited",
        "accepted",
        "real",
        "damaged",
        "pair",
        "one",
        "mixed",
        "shift",
        "intact",
    ]:
        s = metrics[k]["final"]
        print(k, s["misses"], s["falseAdd"], s["falseCut"], s["changed"], s["iou"])


if __name__ == "__main__":
    if "judge" in sys.argv:
        assess()
    else:
        main()
