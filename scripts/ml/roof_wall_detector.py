"""A wall-specific, multi-proposal lower roof detector. Review geometry only."""

import numpy as np
from shapely import Polygon

from . import roof_wall_sections as wall
from .roof_return_fit import tree_predict


def score(features, model):
    x = np.round(np.asarray(features, dtype=float), 5).astype("f4")
    return tree_predict(x, model)


def evidence(f):
    # Across the contact wall, the lower surface, the far eave and both sides.
    return (
        f[2] >= 0.53
        and f[60] <= 0.12
        and f[66] > 1.35
        and f[17] >= 0.47
        and f[47] >= 0.53
        and f[64] >= 0.45
        and f[65] < 0.55
        and f[67] > 0.12
        and f[76] >= 14
    )


def shortlist(p, bank, g, near, scores, seams=()):
    if near is None or not bank:
        return []
    ordered = np.argsort(-np.asarray(scores), kind="stable")
    candidates = []
    for j in ordered:
        row = bank[j]
        q = row["ring"]
        if not np.isfinite(scores[j]) or not evidence(row["x"]):
            continue
        full = wall.join(p, row["edge"], q)
        if full is None:
            continue
        clear = wall.clearance(p, q, g, near, seams)
        if clear not in ("remote", "clear"):
            continue
        shape = Polygon(q)
        if any(shape.intersection(s).area > 0.72 * max(shape.area, s.area) for s, _ in candidates):
            continue
        candidates.append(
            (
                shape,
                dict(
                    index=int(j),
                    score=float(scores[j]),
                    clearance=clear,
                    source=row["source"],
                    outline=list(full.exterior.coords),
                    part=list(shape.exterior.coords),
                    level="unverified",
                    review=True,
                ),
            )
        )
        if len(candidates) >= 3:
            break
    return [a for _, a in candidates]


def physical(f):
    # A substantial section must have a supported drop at the outside edge
    # and along a return. A flimsy or ambiguous front stays in review.
    return (
        f[2] >= 0.75
        and f[17] >= 0.7
        and f[60] < 0.08
        and f[65] < 0.2
        and f[67] > 1.0
        and f[15] >= 1.75
        and f[45] >= 1.75
        and f[30] > 0.2
        and f[72] >= 4.0
    )


def tighter(p, g, near, seams, old, top, bank):
    # The laser can see a raised object beyond the line of the actual eave.
    # Keep the existing, supported smaller draft if it is part of the same roof.
    draft = old.get("draft")
    if not draft or not draft.get("part"):
        return
    patch = Polygon(draft["part"])
    shape = Polygon(top["part"])
    if (
        not patch.is_valid
        or patch.area >= shape.area
        or patch.area < 0.65 * shape.area
        or shape.intersection(patch).area < 0.95 * patch.area
    ):
        return
    for alt in bank:
        if alt["source"] != "colour" or not evidence(alt["x"]):
            continue
        if alt["edge"] != bank[top["index"]]["edge"]:
            continue
        q = np.array(alt["ring"])
        if (
            q.shape != (4, 2)
            or not np.allclose(q, np.array(draft["part"])[:4], atol=1e-4, rtol=0)
            or wall.clearance(p, q, g, near, seams) not in ("clear", "remote")
        ):
            continue
        if alt["x"][11] < 0.5 or alt["x"][26] < 0.5:
            continue
        full = wall.join(p, alt["edge"], q)
        if full is not None:
            return dict(
                top,
                part=list(patch.exterior.coords),
                outline=list(full.exterior.coords),
                source="supported draft",
            )


def context(p, bank, g, near):
    from shapely import box, make_valid

    if not bank or near is None:
        return None
    pts = np.vstack([np.asarray(p.bounds).reshape(2, 2), *[r["ring"] for r in bank]])
    window = box(*(pts.min(0) - 2.5 / g), *(pts.max(0) + 2.5 / g))
    local = []
    for o in near:
        if o.is_empty:
            return None
        if not o.envelope.intersects(window):
            continue
        if not o.is_valid:
            fixed = make_valid(o)
            if (
                not fixed.is_empty
                and not fixed.intersects(window)
                and not o.boundary.intersects(window)
            ):
                continue
            return None
        local.append(o)
    return tuple(local)


def options(p, bank, g, near, scores, old, seams=()):
    if old.get("pick") or old.get("action") in (
        "review cover",
        "dark join",
        "shared boundary",
        "missing photo",
    ):
        return
    near = context(p, bank, g, near)
    if near is None:
        return
    ranked = shortlist(p, bank, g, near, scores, seams)
    if not ranked:
        return
    top = ranked[0]
    f = bank[top["index"]]["x"]
    if not physical(f):
        return
    adjusted = tighter(p, g, near, seams, old, top, bank)
    # On shared sites insist on higher relief, independent colour support
    # and a distant common wall. Never use local clearance to rescue an
    # addition near a different building or across a seam.
    if top["clearance"] == "remote":
        if not adjusted or min(f[15], f[45]) < 2.5 or f[17] < 0.85 or f[60] > 0:
            return
    pick = adjusted or top
    return dict(
        pick=pick,
        depth=f[74],
        area=Polygon(pick["part"]).area * g * g,
        score=top["score"],
        margin=top["score"] - (ranked[1]["score"] if len(ranked) > 1 else 0),
    )


def passes(v, rule):
    return bool(
        rule
        and v
        and v["score"] >= rule["score"]
        and v["depth"] >= rule["depth"]
        and v["area"] >= rule["area"]
    )


def choose(p, bank, g, near, scores, old, rule, seams=()):
    opt = options(p, bank, g, near, scores, old, seams)
    if not passes(opt, rule):
        return old
    result = dict(old, pick=opt["pick"], action="wall fit", draft=None, source="measured")
    for k in ("separate", "hold", "shift", "endScore"):
        result.pop(k, None)
    return result


def load(device="cpu"):
    from pathlib import Path

    from . import roof_oblique_detector as earlier
    from .training.collect_wall_sections import versions
    from .training.reserve_wall_roofs import OUT, digest, read

    lock = read(OUT / "policy.json")
    dev = read(OUT / "dev.json")
    if (
        lock["detector"] != digest(Path(__file__))
        or lock["features"] != versions()
        or lock["validation"] != digest(OUT / "dev.json")
        or lock["weights"] != digest(OUT / "walls.npz")
        or dev["model"] != lock["weights"]
    ):
        raise ValueError("Changed wall detector")
    return earlier.load(device), dict(np.load(OUT / "walls.npz")), dev["rule"]


def propose(p, rgb, g, models, **context):
    """Only extend a missing footprint with complete measured evidence.
    Existing automatic, reviewed and protected polygons stay as supplied.
    """
    from . import roof_laser_proposals as laser
    from . import roof_lower_sections as colour
    from . import roof_oblique_detector as earlier

    parent, model, rule = models
    if context.get("neighbours") is not None:
        context["neighbours"] = tuple(context["neighbours"])
    context["seams"] = tuple(context.get("seams", ()))
    result = earlier.propose(p, rgb, g, parent, **context)
    if (
        not result
        or result.get("accepted")
        or context.get("neighbours") is None
        or context.get("surface") is None
        or context.get("incomplete")
        or context.get("protected")
        or context.get("scope", "footprint") != "footprint"
    ):
        return result
    src = context["surface"]
    origin = context.get("origin", (0.0, 0.0))
    spacing = context.get("spacing", 0.5)
    z = wall.grid(rgb, g, src, origin, spacing)
    if z is None:
        return result
    c = [(i, q, "colour") for i, q, _ in colour.offers(p, rgb, g)]
    h = [
        (a["edge"], a["ring"], "laser")
        for a in laser.proposals(p, rgb.shape, g, src, origin, spacing)
    ]
    options = wall.candidates(p, rgb, g, z, c, h)
    if not options:
        return result
    old = dict(result, action=result["decision"], pick=None)
    new = choose(
        p,
        options,
        g,
        context["neighbours"],
        score([r["x"] for r in options], model),
        old,
        rule,
        context["seams"],
    )
    if new is old:
        return result
    new["accepted"] = new.pop("pick")
    new["decision"] = new.pop("action")
    return new
