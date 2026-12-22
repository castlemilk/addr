"""Suggest corroborated wall sections for review without replacing any accepted outlines."""

from pathlib import Path

from shapely import Polygon

from . import roof_wall_detector as wall_model
from . import roof_wall_sections as wall


def match(p, bank, g, near, scores, old, seams=()):
    if old.get("separate") or old.get("action") not in ("check", "prior draft", "abstain"):
        return
    v = wall_model.options(p, bank, g, near, scores, old, seams)
    if not v:
        return
    top = v["pick"]
    matched = Polygon(top["part"])
    other = "height" if top["source"] == "colour" else "colour"
    winner = bank[top["index"]]
    edge = winner["edge"]
    if top["source"] == "supported draft":
        # The actual outline now comes from the colour proposal. Its supporting
        # geometry must be the distinct, measured winner, never the draft itself.
        if winner["source"] == "colour":
            return
        q = Polygon(winner["ring"])
        share = matched.intersection(q).area / max(matched.area, q.area)
        if share < 0.65:
            return
        seed = next(
            (
                a
                for a in bank
                if a["source"] == "colour"
                and a["edge"] == edge
                and matched.equals(Polygon(a["ring"]))
            ),
            None,
        )
        if seed is None:
            return
        return dict(
            v,
            pick=dict(top, supportIndex=top["index"], agreement=share),
            contrast=min(seed["x"][11], seed["x"][26]),
        )
    near = wall_model.context(p, bank, g, near)
    # Compare independently generated alternatives from the other modality.
    # Require support on the same wall, not just a similarly sized patch.
    best = None
    for j, r in enumerate(bank):
        if (r["source"] == "colour") != (other == "colour") or r["edge"] != edge:
            continue
        if not wall_model.evidence(r["x"]):
            continue
        q = Polygon(r["ring"])
        inter = q.intersection(matched).area
        share = inter / max(matched.area, q.area)
        if share < 0.65 or inter < 0.90 * min(matched.area, q.area):
            continue
        if wall.clearance(p, r["ring"], g, near, seams) not in ("clear", "remote"):
            continue
        features = bank[top["index"]]["x"] if other == "height" else r["x"]
        contrast = min(features[11], features[26])
        if best is None or (share, contrast) > (best[0], best[1]):
            best = (share, contrast, j)
    if not best:
        return
    share, contrast, j = best
    return dict(v, pick=dict(top, supportIndex=j, agreement=share), contrast=contrast)


def select(v, rule, old):
    if not wall_model.passes(v, rule) or v["contrast"] < rule["contrast"]:
        return old
    return dict(old, wallReview=v["pick"])


def load(device="cpu"):
    from .training.reserve_wall_roofs import OUT, digest, read

    obj = read(OUT / "agreement.json")
    if obj["module"] != digest(Path(__file__)) or obj["parent"] != digest(OUT / "policy.json"):
        raise ValueError("Different agreement rule")
    return (*wall_model.load(device)[:2], obj["reviewRule"])


def propose(p, rgb, g, models, **context):
    from . import (
        roof_laser_proposals as laser,
    )
    from . import (
        roof_lower_sections as colour,
    )
    from . import (
        roof_oblique_detector as parent,
    )

    base, weights, rule = models
    if context.get("neighbours") is not None:
        context["neighbours"] = tuple(context["neighbours"])
    context["seams"] = tuple(context.get("seams", ()))
    result = parent.propose(p, rgb, g, base, **context)
    if (
        not result
        or result.get("accepted")
        or context.get("neighbours") is None
        or context.get("incomplete")
        or context.get("protected")
        or context.get("scope", "footprint") != "footprint"
        or context.get("surface") is None
        or result.get("decision") not in ("check", "prior draft", "abstain")
        or not rule
    ):
        return result
    src = context["surface"]
    origin = context.get("origin", (0.0, 0.0))
    spacing = context.get("spacing", 0.5)
    z = wall.grid(rgb, g, src, origin, spacing)
    if z is None:
        return result
    pool = wall.candidates(
        p,
        rgb,
        g,
        z,
        [(i, q, "colour") for i, q, _ in colour.offers(p, rgb, g)],
        [
            (a["edge"], a["ring"], "laser")
            for a in laser.proposals(p, rgb.shape, g, src, origin, spacing)
        ],
    )
    if not pool:
        return result
    old = dict(result, action=result["decision"], pick=None)
    scores = wall_model.score([v["x"] for v in pool], weights)
    opt = match(p, pool, g, context["neighbours"], scores, old, context["seams"])
    new = select(opt, rule, old)
    if new is old:
        return result
    return dict(result, wallReview=new["wallReview"])
