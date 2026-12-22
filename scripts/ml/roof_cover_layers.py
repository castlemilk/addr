"""Keep possible garden and driveway covers visible without expanding the parent by default."""

from pathlib import Path

import numpy as np
from shapely import Polygon

from . import roof_attachment_consensus as previous
from . import roof_cover_appearance as visual
from . import roof_cover_context as features
from . import roof_cover_roles as evidence
from . import roof_cover_route as route
from . import roof_wall_sections as geo
from .roof_return_fit import tree_predict


def detached_hint(main, section, rgb, g, network):
    """Describe a separately detected polygon. Never use the name to infer attachment."""
    if (
        not np.isfinite(g)
        or g <= 0
        or not main.is_valid
        or not section.is_valid
        or main.is_empty
        or section.is_empty
        or section.geom_type != "Polygon"
        or main.distance(section) * g <= 1.25
        or section.interiors
    ):
        return
    box = visual.frames([section.exterior.coords])
    if np.minimum(box, np.array(rgb.shape[1::-1]) - 1 - box).min() * g < 3:
        return
    x = visual.describe(rgb, box, g)
    small, long, area = x[0, :3]
    if not 9 <= area <= 115 or small < 1.9 or section.area * g * g / area < 0.76:
        return
    garden = float(x[0, 30])
    drive = float(x[0, 19])
    hint = "Check detached structure"
    if small >= 2.6 and long >= 4 and drive > 0.50:
        hint = "Check garage or carport"
    elif small / long >= 0.68 and area < 36 and garden > 0.35:
        hint = "Check gazebo or garden shed"
    return dict(
        review=True,
        part=list(section.exterior.coords),
        relation="separate",
        question=hint,
        canopyScore=float(tree_predict(x, network)[0]),
        confirmed=False,
    )


def classify(q, x):
    """Require a fall beyond the eave, not just a high site relative to distant ground."""
    if not q["strong"] or q["gap"] > 0.10 or q["flatness"] < 0.5:
        return "ambiguous"
    if q["depth"] < 3.5 or q["width"] > 1.6 * q["depth"]:
        return "patio or awning"
    if q["height"] >= 4.5 and x[15] >= 3.5:
        return "elevated wing"
    if q["depth"] >= 4 and q["width"] >= 2.6 and q["drive"] >= 0.5:
        return "garage or carport"
    return "lower roof"


def select(p, g, baseline, offers, measurements, rule):
    """Return a footprint option and separately identified, unresolved surfaces."""
    # A lower roof on another wall can corroborate a short step. Neither part
    # is promoted to a verified level. The original eave stays in the graph.
    candidate = route.evaluate(p, baseline, offers, g, rule)
    if baseline:
        if candidate and candidate.get("parts"):
            return candidate, []
        return baseline, []
    visible = []
    for q in sorted(offers, key=route.support, reverse=True):
        if (
            not q["strong"]
            or route.support(q) < rule["score"]
            or q["whole"] < rule["whole"]
            or q["contact"] < 0.70
            or q["area"] < 18
            or min(q["eave"], q["returns"]) < 0.45
        ):
            continue
        if any(
            k["edge"] == q["edge"] or Polygon(k["part"]).intersects(Polygon(q["part"]))
            for k in visible
        ):
            continue
        x = measurements[q["index"]]
        kind = classify(q, x)
        item = dict(q, possibleUse=kind, relation="unresolved")
        # The elevations at the wall and outer eave have to agree on a clear,
        # consistent drop. An upper storey can be inset from both corners.
        consistent = (
            q["source"] in ("colour", "height", "laser")
            and q["gap"] < 0.07
            and abs(q["stepOffset"]) <= rule["offset"]
            and q["stepSpread"] <= 0.25
            and q["alignedFraction"] >= 0.75
            and q["flatness"] >= 0.7
            and x[133] >= 0.65
        )
        # A low garage-sized surface needs support on the outer eave and both
        # returns, as well as depth. A paved approach alone proves no contact.
        deep = (
            kind in ("garage or carport", "lower roof")
            and q["depth"] >= 4
            and q["width"] >= 3
            and q["width"] <= 1.45 * q["depth"]
            and q["wing"] >= 0.80
            and x[15] >= 1.65
            and x[45] >= 1.5
            and q["stepSpread"] <= 0.15
            and abs(q["stepOffset"]) <= 0.35
        )
        if consistent and (kind == "elevated wing" or deep):
            result = route.assemble(p, [dict(item, relation="possible attachment")], g)
            if result:
                return result, visible
        visible.append(item)
    return None, visible


def load(device="cpu"):
    from .training.calibrate_cover_roles import rule
    from .training.collect_cover_options import bundle
    from .training.reserve_contact_check import digest, read
    from .training.reserve_shelter_check import OUT

    if digest(Path(__file__)) != read(OUT / "locked.json")["module"]:
        raise ValueError("Changed routing")
    return previous.load(device), bundle(), rule()


def propose(p, rgb, g, models, **kw):
    """Opt-in review API. Existing accepted geometry, prior suggestions and human decisions are immutable."""
    from . import roof_laser_proposals as laser
    from . import roof_lower_sections as colour
    from . import roof_wall_profile as profile

    base, bundle, policy = models
    for key in ("neighbours", "seams"):
        if kw.get(key) is not None:
            kw[key] = tuple(kw[key])
    result = previous.propose(p, rgb, g, base, **kw)
    near = kw.get("neighbours")
    if (
        not result
        or result.get("accepted")
        or kw.get("incomplete")
        or kw.get("protected")
        or kw.get("scope", "footprint") != "footprint"
        or near is None
        or kw.get("surface") is None
    ):
        return result
    origin = kw.get("origin", (0.0, 0.0))
    spacing = kw.get("spacing", 0.5)
    z = geo.grid(rgb, g, kw["surface"], origin, spacing)
    if z is None:
        return result
    bank = geo.candidates(
        p,
        rgb,
        g,
        z,
        [(i, q, "colour") for i, q, _ in colour.offers(p, rgb, g)],
        [
            (a["edge"], a["ring"], "laser")
            for a in laser.proposals(p, rgb.shape, g, kw["surface"], origin, spacing)
        ],
    )
    for row in bank:
        row["x"] = [round(v, 5) for v in row["x"]]
    ids, x = profile.profiles(p, rgb, g, z, bank)
    if not ids:
        return result
    mat = features.features(rgb, g, bank, ids, x)
    offers = evidence.evidence(
        p,
        bank,
        g,
        near,
        dict(result, action=result["decision"]),
        ids,
        mat,
        evidence.score(mat, bundle),
        kw.get("seams") or (),
    )
    draft, separate = select(
        p, g, result.get("wallReview"), offers, dict(zip(ids, x, strict=True)), policy
    )
    out = dict(result)
    if separate:
        out["separateCovers"] = separate
    if draft and draft.get("parts"):
        out["footprintReview"] = draft
    return out
