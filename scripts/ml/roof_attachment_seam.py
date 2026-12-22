"""Check side extensions against measured wall contact and both exposed returns.

The only mutable choice is the optional review suggestion. Separate, accepted,
protected and party-wall geometries are never replaced by the seam model.
"""

from pathlib import Path

import numpy as np
from shapely import Polygon

from . import roof_wall_detector as base
from . import roof_wall_sections as geo


def rank(p, bank, g, near, old, indices, x, scores, contact, wall, seams=()):
    if (
        old.get("pick")
        or old.get("accepted")
        or old.get("action") not in ("check", "neighbour", "prior draft", "abstain")
        or not len(indices)
    ):
        return []
    local = base.context(p, bank, g, near)
    if local is None:
        return []
    draft = old.get("separate")
    if draft:
        if (
            old.get("hold") != "below acceptance"
            or draft.get("level") != "unverified"
            or not draft.get("review")
            or not draft.get("part")
        ):
            return []
        patch = Polygon(draft["part"])
        if not patch.is_valid or patch.is_empty:
            return []
    options = []
    for j, f, (area, match), (join, fit) in zip(indices, x, scores, contact, strict=True):
        if not np.isfinite([area, match, join, fit, wall[j]]).all():
            continue
        if (
            max(area, match, fit) < 0.09
            or f[60] > 0.21
            or f[65] > 0.38
            or f[66] < 1.10
            or f[69] - f[67] < 0.65
        ):
            continue
        r = bank[j]
        q = r["ring"]
        if geo.clearance(p, q, g, local, seams) != "clear":
            continue
        whole = geo.join(p, r["edge"], q)
        if whole is None:
            continue
        section = Polygon(q)
        if draft:
            share = section.intersection(patch).area
            if share < 0.9 * min(section.area, patch.area) or share < 0.5 * max(
                section.area, patch.area
            ):
                continue
        options.append(
            dict(
                index=int(j),
                source=r["source"],
                score=float(np.sqrt(match * area)),
                areaFit=float(area),
                support=float(match),
                priorFit=float(np.sqrt(fit * join)),
                wallScore=float(wall[j]),
                part=q,
                outline=list(whole.exterior.coords),
                level="unverified",
                review=True,
                clearance="clear",
                corroborated=bool(draft),
                area=section.area * g * g,
                span=float(f[72]),
                depth=float(f[74]),
                both=float(f[191]),
                front=float(f[190]),
                contact=float(f[133]),
                aligned=float(f[251]),
                widthFraction=float(f[78]),
                across=float(f[230]),
                shape=r["source"] == "step",
            )
        )
    return sorted(options, key=lambda r: -r["score"])


def versions():
    from .training.fit_attachment_seams import versions as measured
    from .training.reserve_contact_check import OUT, digest

    return [
        *measured(),
        digest(Path(__file__)),
        digest(OUT / "policy.json"),
        digest(OUT.parent / "agreement.json"),
    ]


def resolve(earlier, baseline, options, rule):
    """Leave ambiguous side covers on their own layer. Return a review option and a reason."""
    if baseline and baseline["clearance"] == "remote":
        return baseline, "protected"
    if not options:
        return baseline, "unchanged"
    top = options[0]
    if baseline:
        # Compare like-for-like. Do not silently replace an existing option with
        # a different shape just because its rank has changed.
        same = next((q for q in options if q["index"] == baseline["index"]), None)
        if same is None:
            return baseline, "unchanged"
        if same["corroborated"] and same["widthFraction"] < 0.8 and (same["shape"] or top["shape"]):
            return None, "uncertain step"
        if same["aligned"] == 0 and same["widthFraction"] < 0.75 and same["depth"] < 3.0:
            return None, "short inset"
        if (
            not same["corroborated"]
            and same["score"] < rule["keep"]
            and same["widthFraction"] < 0.75
        ):
            return None, "weak contact"
        if same["corroborated"] and same["aligned"] == 0 and same["score"] < rule["inset"]:
            return None, "weak inset"
        return baseline, "unchanged"
    straight = top["source"] in ("laser", "colour", "height")
    full = top["aligned"] == 2 and straight and top["widthFraction"] >= 0.90
    if full and earlier and top["front"] >= 0.75 and top["contact"] >= 0.5 and top["depth"] >= 3.0:
        # Only preserve a previously corroborated rectangle when both of its
        # ends also coincide with the measured eave and it is the best fit.
        a = Polygon(earlier["part"])
        b = Polygon(top["part"])
        if a.intersection(b).area >= 0.95 * max(a.area, b.area):
            return top, "two aligned ends"
    if top["score"] < rule["add"] or top["priorFit"] < 0.3:
        return None, "insufficient support"
    if full and top["contact"] >= 0.4 and top["front"] >= 0.30:
        return top, "full wall"
    if (
        not straight
        or top["aligned"] < 1
        or top["front"] < 0.60
        or top["contact"] < 0.65
        or top["depth"] < 3.0
        or top["span"] < 4.0
    ):
        return None, "incomplete edge"
    if top["both"] >= 0.50 or (top["widthFraction"] >= 0.75 and top["both"] >= 0.23):
        return top, "supported returns"
    return None, "weak returns"


def evaluate(p, g, near, old, bank, args, seams=()):
    from . import roof_contact_review as contact
    from . import roof_wall_agreement as agreement

    j, x, v, s, rule, anc, sub, extra, values = args
    match = agreement.match(p, bank, g, near, s, old, seams)
    prev = agreement.select(match, anc, old).get("wallReview")
    if prev and prev["clearance"] == "remote":
        return dict(earlier=prev, baseline=prev, options=[])
    original = contact.candidates(p, bank, g, near, x, j, v, old, seams)
    opts = rank(p, bank, g, near, old, j[sub], extra, values, v[sub], s, seams)
    return dict(earlier=prev, baseline=contact.choose(original, rule), options=opts)


def load(device="cpu"):
    from . import roof_contact_review as contact
    from .training.reserve_contact_check import digest, read
    from .training.reserve_roof_seams import OUT

    cfg = read(OUT / "policy.json")
    if cfg["versions"] != versions() or cfg["weights"] != digest(OUT / "seam.npz"):
        raise ValueError("Unverified seam model")
    return contact.load(device), dict(np.load(OUT / "seam.npz")), cfg["selected"]["policy"]


def propose(p, rgb, g, models, **context):
    from . import roof_attachment_measurements as detail
    from . import roof_contact_review as contact
    from . import roof_laser_proposals as laser
    from . import roof_lower_sections as colour
    from . import roof_oblique_detector as ancestor
    from . import roof_shadow_step as shadow
    from . import roof_wall_profile as profile
    from .training.fit_attachment_seams import infer

    ((parent, walls, anc), wc, rule), ws, policy = models
    for k in ("neighbours", "seams"):
        if context.get(k) is not None:
            context[k] = tuple(context[k])
    out = ancestor.propose(p, rgb, g, parent, **context)
    near = context.get("neighbours")
    src = context.get("surface")
    if (
        not out
        or out.get("accepted")
        or src is None
        or near is None
        or context.get("incomplete")
        or context.get("protected")
        or context.get("scope", "footprint") != "footprint"
    ):
        return out
    origin = context.get("origin", (0.0, 0.0))
    spacing = context.get("spacing", 0.5)
    z = geo.grid(rgb, g, src, origin, spacing)
    if z is None:
        return out
    bank = geo.candidates(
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
    if not bank:
        return out
    for b in bank:
        b["x"] = [round(v, 5) for v in b["x"]]
    j, x = profile.profiles(p, rgb, g, z, bank)
    j = np.asarray(j, dtype=int)
    sub = np.flatnonzero(detail.supported(x)) if len(j) else np.array([], dtype=int)
    mat = detail.measurements(rgb, z, g, bank, j[sub], x[sub])
    values = infer(mat, ws)
    scores = base.score([q["x"] for q in bank], walls)
    seams = context.get("seams") or ()
    plans = evaluate(
        p,
        g,
        near,
        dict(out, action=out["decision"], pick=None),
        bank,
        (j, x, contact.predict(x, wc), scores, rule, anc, sub, mat, values),
        seams,
    )
    chosen, reason = resolve(**plans, rule=policy)
    result = dict(out)
    if chosen:
        result["wallReview"] = chosen
        straight = shadow.simpler(p, rgb, g, bank, chosen, near, seams)
        if straight:
            result["straightReview"] = straight
    if plans["baseline"] or chosen:
        result["attachmentCheck"] = reason
    return result
