"""Optional lower-surface review following the existing eave and wall checks."""

from pathlib import Path

import numpy as np
from shapely import Polygon, contains_xy

from . import roof_section_planes as previous
from . import roof_surface_components as detector
from .roof_return_fit import tree_predict


def features(q):
    m = q["context"]
    x = q["x"]
    return [
        *x,
        *m["cues"],
        *m["appearance"][17:],
        m["width"] * m["depth"],
        m["shared"] * x[14],
        m["extraCorners"],
        min(x[18:21]),
        x[8] * x[14],
        m["rise"] * x[14],
        float(q["clearance"] in ("clear", "remote")),
        abs(m["step"] - 3),
        min(m["width"], m["depth"]),
        m["apron"] * m["flat"],
        m["shadow"],
    ]


def inset(q):
    """A perpendicular upper wall can replace one exposed eave on a sloping infill."""
    x, m = q["x"], q["context"]
    if not (
        m["extraCorners"] <= 0
        and m["bothEnds"]
        and m["depth"] >= 3.5
        and x[22] < -1
        and x[8] >= 0.92
        and x[14] >= 0.82
        and x[15] == 0
        and -0.65 < x[13] < -0.12
        and x[11] < 0.1
        and x[18] >= 0.70
        and x[20] >= 0.70
    ):
        return False
    # The return must land alongside the same upper roof. Only the measured
    # patch is added so samples just outside its edges belong to the original.
    a, b, c, d = np.asarray(q["part"])
    u = (d - a) / m["width"]
    t = np.linspace(0.08, 0.92, 15)[:, None]
    left = a + (b - a) * t - 0.25 * u
    right = d + (c - d) * t + 0.25 * u
    full = Polygon(q["outline"])
    return max(contains_xy(full, *pts.T).mean() for pts in (left, right)) >= 0.60


def shared(q):
    """Signal a surface between buildings without assigning either half to a house."""
    x, m = q["x"], q["context"]
    return (
        q["clearance"] == "close"
        and x[8] >= 0.90
        and x[14] >= 0.82
        and x[15] <= 0.06
        and x[21] < -1.2
        and x[19] > 0.70
        and x[22] > 1.4
        and m["shared"] >= 3
        and m["green"] < 0.15
        and m["apron"] >= 0.48
        and min(m["width"], m["depth"]) >= 4.4
    )


def reason(q):
    m = q["context"]
    # x indices 8 onward are slope-corrected, independent of the absolute site elevation.
    plane, _, _, sx, sy, _, contact, gap, rise, _, front, weaker, stronger = q["x"][8:21]
    if q["clearance"] not in ("clear", "remote"):
        return "near another building"
    if gap > 0.06 or m["gap"] > 0.10 or contact < 0.80 or rise < 1.1 or m["shared"] < 2.7:
        return "check wall continuity"
    if plane < 0.83 or sx > 0.45 or sy > 0.65 or m["green"] > 0.23:
        return "incomplete plane"
    if inset(q):
        return None
    if m["extraCorners"] >= 4 and min(m["width"], m["depth"]) < 3.5:
        return "check shallow cover"
    if front < 0.62 or stronger < 0.62 or weaker < 0.38 or m["step"] < 1.50:
        return "check exposed edges"
    if m["extraCorners"] > 4 or m["depth"] < 2.1 or m["width"] < 2.6:
        return "check corners"
    return None


def priority(q, value):
    # A measured orthogonal wall gives a second contact test for an inset.
    return (value + q["x"][14]) / 2 if inset(q) else value


def choose(rows, values, threshold):
    if len(rows) != len(values):
        raise ValueError("Missing surface scores")
    best = None
    top = threshold
    for i, q in enumerate(rows):
        v = priority(q, values[i])
        if v >= top and not reason(q):
            best, top = i, v
    return best


def review(rows, values, threshold):
    """Keep less certain geometry visible, without folding it into the house."""
    i = choose(rows, values, threshold)
    if i is None:
        joint = [k for k, row in enumerate(rows) if shared(row)]
        if joint:
            i = max(joint, key=lambda k: rows[k]["x"][8])
        elif len(rows) and max(values) >= threshold:
            i = int(np.argmax(values))
        else:
            return None, None
    q = rows[i]
    m = q["context"]
    issue = reason(q)
    result = dict(
        source="height component",
        review=True,
        confirmed=False,
        level="unverified",
        edge=q["edge"],
        part=q["part"],
        score=float(values[i]),
        priority=float(priority(q, values[i])),
        possibleUse=previous.roles.hint(m),
        alignmentM=q["shift"],
        planeSupport=q["x"][8],
        wallContactM=m["shared"],
        edgeSupport=q["x"][18:21],
    )
    if shared(q):
        return None, dict(
            result,
            relation="unresolved",
            reason="possible shared driveway cover",
            possibleUse="garage or carport",
        )
    if issue:
        return None, dict(result, relation="unresolved", reason=issue)
    return dict(
        result,
        outline=q["outline"],
        support="pitched infill" if inset(q) else "independent surface",
    ), None


def load(device="cpu"):
    from .training import collect_surface_parts as bank

    meta = bank.read(bank.OUT / "training.json")
    path = bank.OUT / "selector.npz"
    if (
        meta["model"] != bank.digest(path)
        or meta["policy"] != bank.digest(Path(__file__))
        or meta["detector"] != bank.digest(Path(detector.__file__))
    ):
        raise ValueError("Surface model mismatch")
    with np.load(path, allow_pickle=False) as archive:
        return previous.roles.load(device), dict(archive), meta["chosen"]["threshold"]


def propose(p, rgb, g, models, **kw):
    base, weights, threshold = models
    for k in ("neighbours", "seams"):
        if kw.get(k) is not None:
            kw[k] = tuple(kw[k])
    result = previous.propose(p, rgb, g, base, **kw)
    if (
        not result
        or kw.get("incomplete")
        or kw.get("protected")
        or kw.get("scope", "footprint") != "footprint"
        or kw.get("neighbours") is None
        or kw.get("surface") is None
        or any(
            result.get(k)
            for k in (
                "accepted",
                "footprintReview",
                "wallReview",
                "sectionReview",
                "separateCovers",
            )
        )
    ):
        return result
    z = detector.runs.wall.grid(
        rgb, g, kw["surface"], kw.get("origin", (0.0, 0.0)), kw.get("spacing", 0.5)
    )
    rows = detector.detect(p, rgb, g, z, kw["neighbours"], kw.get("seams") or ())
    if not rows:
        return result
    values = tree_predict(np.asarray([features(q) for q in rows], "f4"), weights)
    draft, question = review(rows, values, threshold)
    if draft:
        return dict(result, footprintReview=draft)
    if question:
        return dict(result, sectionReview=question)
    return result
