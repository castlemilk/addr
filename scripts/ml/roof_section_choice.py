"""Rank one attached cover without allowing the next building to become part of it."""

import numpy as np
from scipy.special import expit
from shapely import distance, intersects, polygons

from . import roof_lower_guard as guard
from . import roof_lower_selection as engine


def votes(response, colour):
    return np.column_stack([response[:, :2], expit(response[:, 2:4].mean(1)), expit(colour)])


def ranks(a):
    # A low raw score for an extension cannot be rescued by an excellent
    # pixel score alone. Two votes for the roof-specific ranking.
    return np.power(a[:, 0] * a[:, 1] * a[:, 2] ** 2 * a[:, 3], 0.2)


def clearance(q, others, g, margin, seams=()):
    shapes = polygons(q)
    ok = np.ones(len(q), dtype=bool)
    for obj in others:
        ok &= distance(shapes, obj) * g > margin
    for boundary in seams:
        ok &= ~intersects(shapes, boundary)
    return ok


def agreed(a, thresholds):
    if not len(a):
        return
    j, k, m = a[:, :3].argmax(0)
    geom, _, learned, colour = a[j]
    if (
        j == k
        and (m == j or geom >= thresholds["strong"])
        and geom >= thresholds["minimum"]
        and learned >= thresholds["rank"]
        and colour >= thresholds["appearance"]
    ):
        return int(j)


def make(p, edges, q, idx, g, other, seams, margin, score):
    ring = guard.clear_sides(q[idx], other, g, margin)
    if ring is None:
        return {"deferred": "neighbour"}
    parts = list(q)
    parts[idx] = ring
    z = np.zeros(len(q))
    z[idx] = score
    return engine.decide(
        p, edges, parts, z, g, dict(clearance=margin, mapped=-1), neighbours=other, seams=seams
    )


def choose(
    p,
    edges,
    q,
    a,
    g,
    policy,
    *,
    neighbours=None,
    seams=(),
    previous=None,
    incomplete=False,
    rgb=None,
):
    """Return an automatic review proposal separately from a conditional shortlist.

    'previous' is a pre-existing machine proposal for the same input, never an edit.
    When there is no full neighbour inventory a competing eave vetoes an extension.
    """
    out = dict(accepted=previous, decision="retained" if previous else "no change", top=[], old=[])
    if (
        not len(q)
        or not np.isfinite(g)
        or g <= 0
        or a.shape != (len(q), 4)
        or not np.isfinite(a).all()
        or (a < 0).any()
        or (a > 1).any()
        or not np.isfinite(q).all()
        or p.geom_type != "Polygon"
        or p.interiors
        or p.is_empty
        or not p.is_valid
    ):
        return out
    other = [] if neighbours is None else neighbours
    unknown = neighbours is None or incomplete
    safe = clearance(q, other, g, policy["margin"], seams)
    scores = ranks(a)
    for key, x in (("old", a[:, 0]), ("top", scores)):
        order = np.argsort(-x, kind="stable")
        out[key] = order[safe[order]][:3].tolist()
    # Veto weak prior extensions on wide imagery too. Earlier non-rectangular
    # predictions were made on different candidate banks, never reuse their index.
    if previous:
        if "part" not in previous or unknown:
            return out
        j = previous["index"]
        if not clearance([previous["part"][:4]], other, g, policy["margin"], seams)[0]:
            out.update(accepted=None, decision="neighbour")
        elif min(a[j, 2:]) >= policy["retain"]:
            return out
        else:
            out.update(accepted=None, decision="insufficient colour or edge support")
    j = agreed(a, policy)
    if j is None:
        return out
    out.update(index=j, votes=a[j].tolist())
    if unknown:
        if rgb is None or a[j, 0] < policy["unmapped"]:
            out["decision"] = "incomplete map"
            return out
        reason = guard.competing_edge(rgb, q[j], g)
        if reason:
            out["decision"] = reason
            return out
    pick = make(p, edges, q, j, g, other, seams, policy["margin"], float(scores[j]))
    if not pick or "outline" not in pick:
        out["decision"] = pick.get("deferred", "invalid") if pick else "invalid"
        return out
    out.update(accepted=pick, decision="selected")
    return out
