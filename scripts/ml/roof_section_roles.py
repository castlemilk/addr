"""Review lower roof sections using structure-specific evidence. Never approve a join."""

from pathlib import Path

import numpy as np
from shapely import Polygon

from . import roof_eave_material as previous
from . import roof_section_context as context

DRIVE = "driveway"
WIDE = "wide return"
OFFSET = "offset driveway"
FULL = "full wall"


def features(p, q, m, g):
    x = previous.rank.features(p, q, g)
    return [
        *x,
        *m["cues"],
        *m["appearance"][17:],
        min(m["width"], m["depth"]),
        m["shared"] * (1 - m["gap"]),
        m["contact"] * m["flat"],
        m["width"] * m["depth"],
        m["step"] * m["flat"],
        min(m["sides"]),
        abs(m["step"] - 3),
        abs(x[66] - 3.2),
    ]


def hint(m):
    """A visual question for the reviewer. It never determines attachment."""
    if m["step"] > 4.6:
        return "elevated roof"
    if m["apron"] >= 0.60 and min(m["width"], m["depth"]) >= 2.6:
        return "garage or carport"
    if m["depth"] < 3.5 or m["width"] >= 1.8 * m["depth"]:
        return "patio or awning"
    if m["garden"] > 0.55 and max(m["width"], m["depth"]) < 6 and m["gap"] > 0.10:
        return "gazebo or garden shed"
    return "lower roof"


def route(q, m):
    # A level dip at the wall, a break in the eave or a low slab all veto
    # the extension, regardless of building use or a high learned score.
    x = q["x"]
    front, left, right = m["sides"]
    if (
        x[2] < 0.80
        or x[17] < 0.80
        or x[60] > 0.06
        or x[65] > 0.25
        or x[66] < 2.2
        or m["contact"] < 0.85
        or m["gap"] > 0.05
        or m["flat"] < 0.90
        or m["step"] < 2.0
        or front < 0.8
        or m["shared"] < 3
        or m["green"] > 0.25
        or m["extraCorners"] > 4
    ):
        return None
    width, depth = m["width"], m["depth"]
    if (
        min(width, depth) >= 2.9
        and width * depth >= 19
        and m["apron"] >= 0.65
        and m["drive"] >= 0.60
        and m["step"] <= 4.6
        and min(left, right) >= 0.55
        and m["shadow"] < 0.95
    ):
        # If the lower structure extends far past the house, require BOTH
        # returns and a clear door-width approach. A short contact is risky.
        if q["run"] >= 0.30 * width:
            if (
                min(left, right) >= 0.8
                and m["apron"] >= 0.85
                and m["shared"] >= 0.5 * width
                and m["sides"][m["door"]] >= 0.8
            ):
                return OFFSET
            return None
        return DRIVE
    if (
        width >= 7.5
        and width >= 2 * depth
        and depth >= 2.5
        and m["step"] >= 2.5
        and m["edge"][0] >= 0.22
        and x[69] - x[67] >= 1.2
    ):
        if m["bothEnds"] and m["extraCorners"] <= 0:
            return FULL
        if max(left, right) >= 0.7 and min(left, right) >= 0.2:
            return WIDE
    return None


def quality(value, role, m):
    # An offset return fares poorly on total supported length. Require
    # independent approach and return evidence for this narrow exception.
    if role == OFFSET:
        return 0.5 * value + 0.5 * min(m["apron"], *m["sides"])
    return value


def shape(p, q, m, g):
    """Retain the high roof, including the wall line behind a new section."""
    full = Polygon(q["outline"])
    box = np.array(q["part"])
    for j, k, length in [(1, 2, m["cuts"][0]), (2, 1, m["cuts"][1])]:
        if length <= 0:
            continue
        corner = box[j]
        u = box[k] - corner
        v = box[0 if j == 1 else 3] - corner
        u = u / np.linalg.norm(u)
        v = v / np.linalg.norm(v)
        # Oversize only the outside of the clip, avoiding floating point slivers.
        cut = Polygon(
            [
                corner - (u + v) / g,
                corner + ((length + 1) * u - v) / g,
                corner + ((length + 1) * v - u) / g,
            ]
        )
        full = full.difference(cut)
    patch = full.difference(p)
    if (
        any(
            not s.is_valid or s.is_empty or s.geom_type != "Polygon" or s.interiors
            for s in [full, patch]
        )
        or p.difference(full).area > 1e-5
        or patch.area * g * g < 12
    ):
        return
    return full, patch


def decide(p, g, rows, obs, values, threshold):
    ranked = []
    questions = []
    for q, m, score in zip(rows, obs, values, strict=True):
        role = route(q, m)
        score = float(score)
        weight = quality(score, role, m)
        if not role or weight < threshold:
            if (
                m["flat"] >= 0.8
                and m["step"] >= 1.7
                and m["sides"][0] >= 0.75
                and m["green"] <= 0.3
                and (score >= 0.20 or m["apron"] >= 0.8)
            ):
                reason = (
                    "possible gap"
                    if m["gap"] > 0.05 or m["contact"] < 0.85
                    else "check exposed ends"
                    if min(m["sides"]) < 0.65
                    else "check attachment"
                )
                questions.append(
                    dict(
                        possibleUse=hint(m),
                        edge=q["edge"],
                        part=q["part"],
                        score=score,
                        reason=reason,
                        review=True,
                        confirmed=False,
                        relation="unresolved",
                    )
                )
            continue
        pair = shape(p, q, m, g)
        if not pair:
            continue
        full, patch = pair
        ranked.append(
            (
                weight,
                patch,
                dict(
                    edge=q["edge"],
                    source="section context",
                    support=role,
                    part=list(patch.exterior.coords),
                    outline=list(full.exterior.coords),
                    level="unverified",
                    possibleUse=hint(m),
                    confirmed=False,
                    review=True,
                    score=score,
                    priority=weight,
                    cornerCutsM=m["cuts"],
                    wallContactM=m["shared"],
                    approach=m["apron"],
                    contact=m["contact"],
                    edgeSupport=m["sides"],
                ),
            )
        )
    if ranked:
        best = max(ranked, key=lambda k: k[0])
        if all(
            b.intersection(best[1]).area >= 0.72 * max(b.area, best[1].area) for _, b, _ in ranked
        ):
            return best[2], None
        return None, None
    return None, max(questions, key=lambda k: k["score"], default=None)


def load(device="cpu"):
    from .training import collect_section_roles as data
    from .training.reserve_section_roles import OUT

    path = OUT / "ranker.npz"
    meta = data.read(OUT / "fit.json")
    if (
        meta["source"] != data.signature()
        or meta["model"] != data.digest(path)
        or meta["policy"] != data.digest(Path(__file__))
    ):
        raise ValueError("Stale section model")
    with np.load(path, allow_pickle=False) as bank:
        return previous.rank.load(device), dict(bank), meta["chosen"]["threshold"]


def propose(p, rgb, g, models, **kw):
    """Opt in with aligned heights and mapped neighbours. Leave human geometry untouched."""
    base, weights, threshold = models
    for key in ("neighbours", "seams"):
        if kw.get(key) is not None:
            kw[key] = tuple(kw[key])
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
                "wallReview",
                "footprintReview",
                "separateCovers",
                "sectionReview",
            )
        )
    ):
        return result
    runs = previous.rank.runs
    z = runs.wall.grid(rgb, g, kw["surface"], kw.get("origin", (0.0, 0.0)), kw.get("spacing", 0.5))
    rows = runs.candidates(p, rgb, g, z, kw["neighbours"], kw.get("seams") or ())
    if not rows:
        return result
    obs = context.evidence(p, rgb, g, z, rows)
    x = np.array([features(p, q, m, g) for q, m in zip(rows, obs, strict=True)], "f4")
    values = previous.rank.tree_predict(x, weights)
    outline, question = decide(p, g, rows, obs, values, threshold)
    if outline:
        return dict(result, footprintReview=outline)
    if question:
        return dict(result, sectionReview=question)
    return result
