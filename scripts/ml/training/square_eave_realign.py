"""Use three proven sides to orient the last eave on a four-sided roof."""

from pathlib import Path

import numpy as np
from shapely import Polygon

from . import protect_eave_realign as parent
from .reserve_eave_realign import OUT, WORK, digest, read, save, source

PRED = WORK / "square.json"
LOCK = OUT / "square-lock.json"


def complete(p, q):
    # Three known sides, two shared opposite corners. No operation on returns / holes.
    if p.equals(q) or len(p.exterior.coords) != 5 or p.interiors or q.interiors:
        return q
    a = np.asarray(p.exterior.coords[:-1])
    v = np.asarray(q.exterior.coords[:-1])
    shared = np.linalg.norm(a[:, None] - v[None], axis=2).min(axis=1) < 1e-5
    if shared.sum() != 2:
        return q
    idx = np.flatnonzero(shared & np.roll(shared, -1))
    if len(idx) != 1:
        return q
    left, right, b, c = np.roll(a, -int(idx[0]), axis=0)
    along = right - left
    unit = along / max(np.linalg.norm(along), 1.0e-8)
    n = np.array([-unit[1], unit[0]])
    if (c - left) @ n < 0:
        n = -n
    # Across the intact depth, reject more than one native pixel of sideways drift.
    if max(abs((b - right) @ unit), abs((c - left) @ unit)) > 1.0:
        return q
    length = max((v - left) @ n)
    d1 = (b - right) @ n
    d2 = (c - left) @ n
    if length <= 0 or min(d1, d2) < length:
        return q
    out = Polygon(
        [left, right, right + (b - right) * (length / d1), left + (c - left) * (length / d2)]
    )
    if not out.is_valid or (q - out).area > 1.0e-5 or (out - p).area > 1.0e-5:
        return q
    return out if out.area > q.area + 1e-5 else q


def apply(r):
    if r["kind"] == "upper":
        return r
    s = r["shapes"]
    q = complete(source.poly(s["before"]), source.poly(s["after"]))
    return dict(r, shapes=dict(s, buffered=s["after"], after=source.dump(q)))


def run():
    if parent.signature() != read(parent.LOCK):
        raise ValueError("Unsealed parent")
    return {k: [apply(r) for r in rows] for k, rows in read(parent.PRED).items()}


def signature():
    return {
        str(p): digest(p)
        for p in (
            parent.LOCK,
            Path(__file__),
            PRED,
            Path(parent.earlier.masks.grade.__file__),
            Path(parent.earlier.masks.grade.scoring.__file__),
        )
    }


if __name__ == "__main__":
    save(PRED, run())
    save(LOCK, signature())
    print("sealed", digest(LOCK))
