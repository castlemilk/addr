"""Optional review proposals. No authorisation to edit an accepted footprint."""

from pathlib import Path

import numpy as np
from shapely import Polygon

from . import (
    roof_wall_detector as checks,
)
from . import (
    roof_wall_profile as profile,
)
from . import (
    roof_wall_sections as geo,
)


def candidates(p, bank, g, near, x, indices, scores, old, seams=()):
    if (
        not len(indices)
        or old.get("pick")
        or old.get("action") not in ("check", "abstain", "prior draft", "neighbour")
    ):
        return []
    nearby = checks.context(p, bank, g, near)
    if nearby is None:
        return []
    surface = old.get("separate")
    if surface:
        if (
            old.get("hold") != "below acceptance"
            or surface.get("level") != "unverified"
            or not surface.get("review")
            or not surface.get("part")
        ):
            return []
        patch = Polygon(surface["part"])
        if patch.is_empty or not patch.is_valid:
            return []
    out = []
    for j, f, (join, fit) in zip(indices, x, scores, strict=True):
        if not np.isfinite([join, fit]).all() or fit < 0.045 or join < 0.035:
            continue
        row = bank[j]
        q = row["ring"]
        # Direct evidence for a gap, an intervening ledge, or an open edge.
        if (
            f[2] < 0.45
            or f[60] > 0.14
            or f[129] > 0.2
            or f[65] > 0.3
            or f[66] < 1.15
            or f[17] < 0.4
            or f[47] < 0.4
            or f[130] > 0.65
            or f[127] < 0.27
        ):
            continue
        clear = geo.clearance(p, q, g, nearby, seams)
        if clear != "clear":
            continue
        full = geo.join(p, row["edge"], q)
        if full is None:
            continue
        shape = Polygon(q)
        # A machine draft may be compared with another fit to the same
        # section. Keep the independent layer intact even on agreement.
        if surface:
            shared = shape.intersection(patch).area
            if shared < 0.90 * min(shape.area, patch.area) or shared < 0.50 * max(
                shape.area, patch.area
            ):
                continue
        out.append(
            dict(
                index=int(j),
                source=row["source"],
                join=float(join),
                fit=float(fit),
                score=float(np.sqrt(join * fit)),
                corroborated=bool(surface),
                contact=float(f[133]),
                physical=bool(checks.physical(f)),
                area=float(shape.area * g * g),
                relief=float(f[69] - f[67]),
                clearance=clear,
                outline=list(full.exterior.coords),
                part=list(shape.exterior.coords),
                level="unverified",
                review=True,
            )
        )
    return sorted(out, key=lambda r: -r["score"])


def choose(rows, rule):
    if not rows or not rule:
        return
    r = rows[0]
    if r["corroborated"]:
        if (
            rule.get("alternatives", False)
            and r["score"] >= 0.45
            and r["contact"] >= 0.75
            and r["relief"] >= 0.65
        ):
            return r
        return
    if (
        r["score"] < rule["threshold"]
        or r["contact"] < rule["contact"]
        or r["area"] < rule["minArea"]
        or r["relief"] < 0.65
        or (rule["physical"] and not r["physical"])
    ):
        return
    return r


def predict(x, w):
    from .training.train_contact_profiles import predict as run

    return run(x, w)


def versions():
    from .training import train_contact_profiles as learn
    from .training.reserve_contact_check import digest

    return [
        digest(Path(a))
        for a in (__file__, profile.__file__, geo.__file__, checks.__file__, learn.__file__)
    ]


def load(device="cpu"):
    from . import roof_wall_agreement as earlier
    from .training.reserve_contact_check import OUT, digest, read

    policy = read(OUT / "policy.json")
    if versions() != policy["version"] or digest(OUT / "contact.npz") != policy["weights"]:
        raise ValueError("Different contact model")
    return (
        earlier.load(device),
        dict(np.load(OUT / "contact.npz")),
        dict(policy["rule"], alternatives=True),
    )


def propose(p, rgb, g, models, **context):
    from . import (
        roof_laser_proposals as laser,
    )
    from . import (
        roof_lower_sections as colour,
    )
    from . import (
        roof_shadow_step as step,
    )
    from . import (
        roof_wall_agreement as earlier,
    )

    for key in ("neighbours", "seams"):
        if context.get(key) is not None:
            context[key] = tuple(context[key])
    parent, weights, rule = models
    out = earlier.propose(p, rgb, g, parent, **context)
    if (
        not out
        or out.get("accepted")
        or context.get("neighbours") is None
        or context.get("surface") is None
        or context.get("incomplete")
        or context.get("protected")
        or context.get("scope", "footprint") != "footprint"
    ):
        return out
    previous = out.get("wallReview")
    if previous and previous["clearance"] == "remote":
        return out
    result = dict(out)
    result.pop("wallReview", None)
    if out.get("decision") not in ("abstain", "prior draft", "check", "neighbour"):
        return result
    h = context["surface"]
    origin = context.get("origin", (0.0, 0.0))
    spacing = context.get("spacing", 0.5)
    z = geo.grid(rgb, g, h, origin, spacing)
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
            for a in laser.proposals(p, rgb.shape, g, h, origin, spacing)
        ],
    )
    for row in bank:
        row["x"] = [round(v, 5) for v in row["x"]]
    indices, x = profile.profiles(p, rgb, g, z, bank)
    near = context["neighbours"]
    seams = context.get("seams", ())
    rows = candidates(
        p, bank, g, near, x, indices, predict(x, weights), dict(out, action=out["decision"]), seams
    )
    pick = choose(rows, rule)
    if pick:
        result["wallReview"] = pick
        alt = step.simpler(p, rgb, g, bank, pick, near, seams)
        if alt:
            result["straightReview"] = alt
    return result
