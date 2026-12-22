"""Calibrate non-destructive whole-section additions separately from cut-and-move edits."""

import numpy as np
from shapely import Polygon

from .. import roof_context as geom
from . import train_roof_context as train
from .data_level_contours import dump
from .reserve_roof_context import OUT, digest, read, seal

CHOICE = OUT / "add-only.json"


def add(p, q, g, x, others=()):
    """Each new component must share a broad side with the original. Retain all original corners and openings."""
    if x[30] > 0.025:
        return None, "moving outline"
    if min(x[34], x[39]) < 0.75:
        return None, "weak in one crop"
    ext = q - p
    pieces = sorted(
        (
            v
            for v in getattr(ext, "geoms", [ext])
            if v.geom_type == "Polygon" and v.area * g * g >= 1
        ),
        key=lambda v: -v.area,
    )
    if not pieces or pieces[0].area < 0.90 * ext.area:
        return None, "fragmented"
    wing = pieces[0]
    if any(wing.intersection(Polygon(r)).area > 0.01 for r in p.interiors):
        return None, "opening"
    if any(wing.distance(v) * g < 0.20 for v in others):
        return None, "mapped neighbour"
    width = min(wing.minimum_rotated_rectangle.exterior.length, wing.length)
    if 2 * wing.area / width * g < 0.55:
        return None, "thin strip"
    side = min(
        np.linalg.norm(
            np.diff(np.array(wing.minimum_rotated_rectangle.exterior.coords), axis=0), axis=1
        )
    )
    length = wing.boundary.intersection(p.boundary.buffer(0.035 / g)).length
    if length * g < 2.1 or length < 0.68 * side:
        return None, "short contact"
    # Without a single mask covering both surfaces, discount narrow connectors across an open gap.
    if min(x[5], x[12]) < 0.80 and wing.buffer(-0.30 / g).distance(p) * g > 0.48:
        return None, "gap"
    # Intersecting overlay slivers can be close without sharing a side.
    output = p.union(wing)
    if (
        output.geom_type != "Polygon"
        or not output.is_valid
        or len(output.interiors) != len(p.interiors)
    ):
        return None, "open join"
    return output, "shared eave"


def join(opts, j, m, g, near=()):
    if j == 0 or m[j] <= 0:
        return None, "no gain"
    p = Polygon(*opts[0]["shape"])
    return add(p, Polygon(*opts[j]["shape"]), g, opts[j]["x"], near)


def calibration():
    model, _ = train.reload()
    batch = train.data()
    labels = {r["id"]: r for r in train.parent.development("calibration")}
    rows = []
    for k, r in labels.items():
        if k not in batch:
            continue
        opts = batch[k]["options"]
        j, _, _, m = train.selection(model, opts, 0)
        p = Polygon(*opts[0]["shape"])
        y = Polygon(*r["full"])
        q, why = join(opts, j, m, r["g"])
        gain, _, bad, cut, _ = train.labels(p, q or p, y, r["g"])
        rows.append(
            dict(
                id=k,
                reason=why,
                score=float(m[j]),
                after=dump(q) if q else None,
                gain=gain,
                add=bad,
                cut=cut,
            )
        )
        print(k, why, round(m[j], 3), round(gain, 3), bad, cut)
    tests = []
    for t in (0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 1.1):
        live = [z for z in rows if z["after"] and z["score"] >= t]
        tests.append(
            dict(
                t=t,
                n=len(live),
                gain=sum(z["gain"] for z in live) / len(labels),
                errors=sum(bool(z["add"] or z["cut"] or z["gain"] < 0) for z in live),
            )
        )
    selected = max((a for a in tests if not a["errors"]), key=lambda a: (a["gain"], a["t"]))
    print(selected)
    seal(
        CHOICE,
        dict(
            selected=selected,
            tests=tests,
            rows=rows,
            files={str(f): digest(f) for f in (__file__, train.RULES, geom.__file__)},
        ),
    )


def threshold():
    meta = read(CHOICE)
    for k, v in meta["files"].items():
        if digest(k) != v:
            raise ValueError(k)
    return meta["selected"]["t"]


if __name__ == "__main__":
    calibration()
