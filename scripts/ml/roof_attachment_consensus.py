"""Require physical disagreement to withdraw an outline. Keep unmatched surfaces separate."""

from pathlib import Path

import numpy as np
from shapely import Polygon

from . import roof_attachment_seam as model
from . import roof_shadow_step


def variants(plans, cut):
    """Return the previous shortlist, the first trial and the revised review choice."""
    trial, why = model.resolve(**plans, rule=cut)
    prev = plans["baseline"]
    opts = plans["options"]
    # Confidence alone cannot cancel a previously supported return.
    if prev:
        if why in ("short inset", "uncertain step"):
            return trial, None, why
        return trial, prev, "preserve" if not trial else why
    if why == "two aligned ends":
        return trial, trial, why
    if not opts:
        return trial, None, why
    q = opts[0]
    if q["source"] not in ("laser", "height", "colour") or q["priorFit"] < 0.3:
        return trial, None, "weak edge"
    # Full-wall hypotheses may be small side covers, even with a height
    # transition on all sides. Require a colour and a height footprint.
    if q["aligned"] == 2:
        if not trial or q["area"] < 30:
            return trial, None, "unverified cover"
        patch = Polygon(q["part"])
        for alt in opts[1:]:
            if (alt["source"] == "colour") == (q["source"] == "colour"):
                continue
            candidate = Polygon(alt["part"])
            if patch.intersection(candidate).area >= 0.8 * max(patch.area, candidate.area):
                return trial, trial, "corroborated full wall"
        return trial, None, "unverified span"
    if why == "supported returns":
        return trial, trial, why
    # A missed projection may have support at both ends but a short span
    # along the main wall. Require contact across the outer eave as well.
    if (
        q["aligned"] == 1
        and q["score"] >= 0.4
        and q["both"] >= 0.65
        and q["front"] >= 0.65
        and q["area"] >= 40
        and q["contact"] >= 0.75
        and q["priorFit"] >= 0.40
        and not q["shape"]
    ):
        return trial, q, "two returns"
    return trial, None, why


def versions():
    from .training.reserve_contact_check import digest

    return [digest(Path(__file__)), digest(Path(roof_shadow_step.__file__)), *model.versions()]


def load(device="cpu"):
    from .training.reserve_contact_check import read
    from .training.reserve_extension_check import OUT

    if versions() != read(OUT / "rule.json")["versions"]:
        raise ValueError("Changed attachment decision")
    return model.load(device)


def propose(p, rgb, g, models, **context):
    """One source for the measured candidate bank and the locked review rules."""
    from . import roof_attachment_measurements as detail
    from . import roof_contact_review as contact
    from . import roof_laser_proposals as laser
    from . import roof_lower_sections as colour
    from . import roof_oblique_detector as ancestor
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
    z = model.geo.grid(rgb, g, src, origin, spacing)
    if z is None:
        return out
    bank = model.geo.candidates(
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
    scores = model.base.score([q["x"] for q in bank], walls)
    seams = context.get("seams") or ()
    plans = model.evaluate(
        p,
        g,
        near,
        dict(out, action=out["decision"], pick=None),
        bank,
        (j, x, contact.predict(x, wc), scores, rule, anc, sub, mat, infer(mat, ws)),
        seams,
    )
    _, chosen, reason = variants(plans, policy)
    result = dict(out)
    if chosen:
        result["wallReview"] = chosen
        alt = roof_shadow_step.simpler(p, rgb, g, bank, chosen, near, seams)
        if alt:
            result["straightReview"] = alt
    if plans["baseline"] or chosen:
        result["attachmentCheck"] = reason
    return result
