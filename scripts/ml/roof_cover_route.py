"""Keep cover proposals as separate surfaces. Aggregate only independent, supported walls."""

import math

import numpy as np
from shapely import Polygon

from . import roof_wall_sections as geo


def intent(q):
    """Review prompts only. No purpose or ownership label can approve an attachment."""
    if q["role"] in ("unresolved surface", "possible gap"):
        return "Check the ground or a gap"
    if q["role"] == "short cover":
        return "Check for a covered patio or awning"
    if q["width"] >= 2.6 and q["depth"] >= 4 and q["drive"] >= 0.50:
        return "Check for a garage or carport"
    return "Check the lower roof"


def anchored(p, q, g):
    xy = geo.axes(p)
    j = q["edge"]
    return (
        min(
            np.linalg.norm(xy[j] - q["part"][0]),
            np.linalg.norm(xy[(j + 1) % len(xy)] - q["part"][-1]),
        )
        * g
        <= 0.35
    )


def support(q):
    return math.sqrt(q["wing"] * q["quality"])


def options(p, offers, g, rule):
    """Require a visible edge which carries on from an existing house corner."""
    ok = []
    for q in offers:
        if (
            q["source"] != "colour"
            or not q["strong"]
            or not anchored(p, q, g)
            or q["gap"] > 0.10
            or q["flatness"] < 0.5
            or q["eave"] < 0.45
            or q["returns"] < 0.45
            or q["width"] < 3
            or q["area"] < 18
            or q["contact"] < 0.70
        ):
            continue
        # If the height break falls well inside the new section, a dark
        # connecting strip can be ground between two structures.
        if q["stepOffset"] > rule["offset"] or q["stepSpread"] > 0.25:
            continue
        if q["whole"] < rule["whole"] or support(q) < rule["score"]:
            continue
        if q["role"] == "short cover" or q["depth"] < rule["depth"]:
            continue
        ok.append(q)
    return sorted(ok, key=support, reverse=True)


def assemble(p, parts, g):
    """Splice returns into their original edges so tiny roundoff cannot split a union."""
    by_wall = {q["edge"]: q for q in parts}
    if (
        not parts
        or len(by_wall) != len(parts)
        or any(not q.get("review") or q.get("clearance") != "clear" for q in parts)
    ):
        return
    xy = geo.axes(p)
    patches = []
    ring = []
    for i, a in enumerate(xy):
        ring.append(a)
        if i not in by_wall:
            continue
        q = by_wall[i]["part"]
        if geo.join(p, i, q) is None:
            return
        section = Polygon(q)
        if any(section.distance(o) * g < 0.25 for o in patches):
            return
        patches.append(section)
        ring.extend(q)
    if len(patches) != len(parts):
        return
    ring = np.array(ring)
    shape = Polygon(ring[np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1) > 1e-6])
    if (
        not shape.is_valid
        or shape.interiors
        or shape.area > p.area * 1.75
        or p.difference(shape).area > 1e-5
        or any(q.difference(shape).area > 1e-5 for q in patches)
        or abs(shape.area - p.area - sum(s.area for s in patches)) > 1e-5
    ):
        return
    return dict(outline=list(shape.exterior.coords), parts=parts, review=True, level="unverified")


def companion(q, first):
    """A shallow step may be weak at the far rim. Require both side returns and a matching level."""
    if (
        q["edge"] == first["edge"]
        or q["role"] != "short cover"
        or q["source"] != "colour"
        or not q["strong"]
        or q["gap"] > 0.06
        or q["contact"] < 0.85
        or q["returns"] < 0.80
        or q["flatness"] < 0.50
        or q["eave"] < 0.1
        or q["span"] > 0.90
        or q["area"] < 12
        or abs(q["height"] - first["height"]) > 0.40
        or q["depth"] < 1.8
    ):
        return False
    return True


def evaluate(p, baseline, offers, g, rule):
    choices = options(p, offers, g, rule)
    first = (
        next((q for q in offers if q["index"] == baseline["index"]), None)
        if baseline
        else next(iter(choices), None)
    )
    result = baseline
    if first is None:
        return result
    if (
        baseline
        and first["stepOffset"] > 0.50
        and first["alignedFraction"] < 0.75
        and first["wallEnd"] > 0.50
        and first["span"] < 0.90
        and baseline.get("clearance") == "clear"
    ):
        return None
    if baseline is None:
        result = assemble(p, [first], g)
        if not result:
            return None
    if (
        not first["strong"]
        or first["area"] < 18
        or first["contact"] < 0.70
        or first["eave"] < 0.5
        or first["flatness"] < 0.65
        or support(first) < 0.3
    ):
        return result
    others = sorted(
        (q for q in offers if companion(q, first) and support(q) >= rule["pair"]),
        key=support,
        reverse=True,
    )
    for other in others:
        both = assemble(p, [first, other], g)
        if both and Polygon(result["outline"]).difference(Polygon(both["outline"])).area < 1e-5:
            return both
    return result
