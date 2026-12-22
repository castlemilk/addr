"""A sharp internal return invalidates the interpretation as a single interrupted eave."""

import numpy as np
from shapely import Polygon

from ..roof_corner_anchors import spans
from . import apply_eave_bearings as engine
from .reserve_eave_bearings import OUT, WORK, confirm, files, read, seal

PRED = WORK / "protected.json"
LOCK = OUT / "protected-lock.json"


def crosses_return(p, q):
    v = spans(p)[0]
    kept = set(map(tuple, q.exterior.coords))
    omitted = np.array([tuple(point) not in kept for point in v])
    if not omitted.any() or len(kept) + int(omitted.sum()) != len(v):
        return True
    if np.sum(omitted & ~np.roll(omitted, 1)) != 1:
        return True
    delta = np.roll(v, -1, 0) - v
    turn = (delta * np.roll(delta, 1, axis=0)).sum(1)
    return bool((turn[omitted] <= 0).any())


def safeguard(rows, pred):
    for k, z in pred.items():
        if z["picks"]["final"] is None:
            continue
        start = rows[k]["start"]
        if crosses_return(Polygon(*start), Polygon(*z["final"])):
            z["picks"]["final"] = None
            z["final"] = start
            z["reason"] = "sharp return"
    return pred


def signature():
    return files(
        engine.LOCK,
        engine.REPORT,
        PRED,
        __file__,
        OUT / "guard.md",
        engine.past.prior.D / "final_eave_bearings.py",
    )


def main():
    confirm(read(engine.LOCK)["files"])
    out = safeguard(engine.inputs(), read(engine.PRED))
    seal(PRED, out)
    seal(LOCK, dict(files=signature()))
    print("Withheld", sum(z["reason"] == "sharp return" for z in out.values()))


if __name__ == "__main__":
    main()
