"""Bound an inferred ridge by the intersection of two opposing, outward roof folds."""

import hashlib
import inspect
import json
from functools import lru_cache

import numpy as np

from . import ridge_stop_choice as core


def supports(lines, slot, side, g):
    seed = core.parent.geom.base.path(lines[slot]) * g
    u = core.parent.unit(seed[side] - seed[1 - side])
    n = core.parent.geom.normal(u)
    anchor = seed[side]
    parts = [[], []]
    for line in lines:
        if line["kind"] not in ("hip", "valley") or len(line["points"]) != 2:
            continue
        q = core.parent.geom.base.path(line) * g
        side_off = (q - anchor) @ n
        inner = int(np.argmin(abs(side_off)))
        a = q[inner]
        v = q[1 - inner] - a
        size = np.linalg.norm(v)
        if size < 1.18:
            continue
        v = v / size
        op = v @ u
        if op < 0.11 or op > 0.93 or abs((a - anchor) @ n) > 0.95:
            continue
        if v @ n * side_off[1 - inner] <= 0:
            continue
        station = (a - anchor) @ u
        if station < -1.55:
            continue
        parts[int(v @ n > 0)].append((a, v, size, line["kind"], station))
    return anchor, u, n, parts


def crossing(lines, slot, end, g):
    anchor, u, n, sides = supports(lines, slot, end, g)
    out = []
    for a, va, la, ka, sa in sides[0]:
        for b, vb, lb, kb, sb in sides[1]:
            if abs(sa - sb) > 1.10:
                continue
            det = core.parent.geom.cross(va, vb)
            if abs(det) < 0.44:
                continue
            t = core.parent.geom.cross(b - a, vb) / det
            p = a + t * va
            gaps = [np.linalg.norm(p - a), np.linalg.norm(p - b)]
            # Both photographed/detected arms must approach the intersection.
            # A distant intersection of imaginary extensions is not a stop.
            if max(gaps) > min(1.05, 0.42 * min(la, lb)) or abs((p - anchor) @ n) > 0.76:
                continue
            if min(la, lb) < 1.4:
                continue
            station = float((p - anchor) @ u)
            if station < -1.4:
                continue
            balance = min(la, lb) / max(la, lb)
            score = float(
                np.exp(-0.85 * max(gaps) - 0.40 * abs((p - anchor) @ n))
                * (0.70 + 0.30 * balance)
                * (0.83 + 0.17 * (ka == kb == "hip"))
            )
            out.append((station, p, score, ka, kb))
    return sorted(out, key=lambda q: q[0])


def cap(z, s, i, value, cert, joints, threshold):
    qualified = [q for q in joints if q[2] >= threshold]
    if not qualified:
        return i, value, cert
    for station, *_ in qualified:
        # A high-confidence opposing pair near the current tip protects a true
        # stop even if another collinear stroke continues out to the mapped eave.
        if i and z.advance[i] > station + 0.43 and station >= -1.35:
            return 0, value, None
    return i, value, cert


def signature():
    return hashlib.sha256(
        "".join(inspect.getsource(f) for f in (supports, crossing, cap)).encode()
    ).hexdigest()


@lru_cache(maxsize=1)
def threshold():
    card = json.loads((core.OUT / "wing" / "hip-junctions.json").read_bytes())
    if card["geometry"] != signature() or card["parent"] != core.parent.whole.sha(
        core.OUT / "wing" / "fragment-selection.json"
    ):
        raise ValueError("Paired hip stops changed")
    return card["cut"]
