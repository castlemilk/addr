"""Diagnose a local stretch competing with a whole-photo offset. No live writes."""

import numpy as np
from shapely import Polygon, union_all

from . import roof_eave_evidence as model
from . import roof_photo_alignment as optical


def alternative(p, rgb, g, near, decision):
    if decision["status"] in ("offset", "supported", "unavailable") or near is None:
        return
    if model.frame(p, g, rgb.shape) is None:
        return
    x, n, _lens, start, finish, delta, margin, spread = optical.diagnostics(p, rgb, g)
    if not (0.5 <= np.linalg.norm(delta) < 2.45 and spread <= 0.35 and margin > 0.02):
        return
    projection = n @ delta
    off = start["off"]
    evidence = (abs(off) > 0.4) & (abs(projection - off) < 0.50) & (start["peak"] > 0.34)
    if not (evidence & np.roll(evidence, 2)).any():
        return
    if not (
        finish["opposed"]
        and finish["sides"] == 4
        and finish["support"] >= 0.56
        and finish["support"] - start["support"] >= 0.15
    ):
        return
    q = Polygon(x + delta / g)
    if model.frame(q, g, rgb.shape) is None or not np.isclose(q.area, p.area, rtol=1e-7):
        return
    drawn = Polygon(decision["proposal"]) if decision["proposal"] else p
    actual = start
    if decision["proposal"]:
        view = model.frame(drawn, g, rgb.shape)
        if view is None:
            return
        actual = optical.inspect(optical.scan(rgb, g, *view, np.zeros(2)), *view[1:])
    if finish["support"] <= actual["support"] + 0.04:
        return
    other = union_all(near)
    extra = q.difference(p).intersection(other).area * g * g
    before = p.intersection(other).area * g * g
    problem = "new intersection" if extra > 0.01 else "existing overlap" if before > 1 else None
    return dict(
        shift=delta.round(3).tolist(),
        gapM=round(drawn.hausdorff_distance(q) * g, 3),
        overlapM2=round(extra, 4),
        blocked=problem,
        original=optical._evidence(start),
        current=optical._evidence(actual),
        alternative=optical._evidence(finish),
        proposal=None if problem else np.array(q.exterior.coords).tolist(),
    )
