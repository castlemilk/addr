"""Whole-level synthetic offsets and clean controls on unchanged native pixels."""

import hashlib

import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from .. import run_offsets as geom
from .data_level_contours import dump


def perturb(p, g, key):
    """No pixel changes. A shared corner, global misplacement and a mix are distinct errors."""
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))
    yield "intact", p
    r = geom.Ring.make(p, g)
    heading = rng.uniform(0, 2 * np.pi)
    delta = np.array([np.cos(heading), np.sin(heading)]) * rng.uniform(0.55, 1.6)
    yield "shift", translate(p, *(delta / g))
    if not r.eligible:
        return
    for name in ("pair", "mixed", "one"):
        for _ in range(12):
            turns = rng.permutation(len(r.v))
            d = np.zeros(len(turns))
            a = turns[0]
            sign = rng.choice([-1, 1])
            d[a] = sign * rng.uniform(0.55, 1.75)
            if name != "one":
                d[a - 1] = -sign * rng.uniform(0.42, 1.46)
            if name == "mixed":
                d += r.n @ (delta * 0.54)
                if len(d) > 5:
                    d[turns[2]] += sign * rng.uniform(0.32, 1.1)
            q = r.move(d)
            if q is not None and q.hausdorff_distance(p) * g > 0.38:
                yield name, q
                break


def propose(model, frame, p, g):
    offers, reason = geom.alternatives(p, frame, g, model)
    return [
        dict(kind=o.kind, shape=dump(o.shape), offset=o.offsets, quality=o.quality) for o in offers
    ], reason


def scores(p, q, y, g):
    part = q - p
    cut = p - q
    area = y.area * g * g
    add = part.area * g * g
    remove = cut.area * g * g
    spill = part.difference(y).area * g * g
    good = cut.intersection(y).area * g * g
    return dict(
        iou=q.intersection(y).area / q.union(y).area,
        gap=q.hausdorff_distance(y) * g,
        falseAdd=bool(add > 0.01 and spill > 0.35 * add),
        falseCut=bool(remove > 0.01 and good > 0.35 * remove),
        correctArea=area,
        loss=good + spill,
        net=add + remove - 2 * (good + spill),
    )


def development_record(p, y, g, mode, model, frame, key, scope):
    proposals, reason = propose(model, frame, p, g)
    base = scores(p, p, y, g)
    for offer in proposals:
        q = Polygon(*offer.pop("shape"))
        offer["target"] = scores(p, q, y, g)
    return dict(id=key, scope=scope, mode=mode, base=base, choices=proposals, skip=reason)
