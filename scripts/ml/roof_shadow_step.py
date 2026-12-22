"""Flag ambiguous steps in a review draft. Never replace an accepted outline."""

import numpy as np
from shapely import Polygon

from . import roof_wall_detector as model
from . import roof_wall_sections as geo
from .roof_oblique_eaves import samples


def simpler(p, rgb, g, bank, pick, neighbours, seams=()):
    if not pick or pick.get("source") != "step" or neighbours is None:
        return
    step = bank[pick["index"]]
    if step["source"] != "step" or not Polygon(step["ring"]).equals(Polygon(pick["part"])):
        return
    a, b, c, d, e, f = q = np.array(step["ring"])
    w = np.linalg.norm(a - f)
    h1, h2 = np.linalg.norm(b - a), np.linalg.norm(e - f)
    # Only question an outward spur. Replacing an inward notch can join a neighbour.
    if h2 > h1:
        a, b, c, d, e, f = q[::-1]
        h1, h2 = h2, h1
    if np.linalg.norm(b - c) > w / 3 or (h1 - h2) * g < 1.0:
        return
    # Inspect the extension alone, not the median over the well-lit main roof.
    t = np.linspace(0.1, 0.9, 15)
    pos = d[None, None, :] + t[None, :, None] * (c - d) + t[:, None, None] * (b - c)
    values = samples(rgb, pos).mean(-1)
    if np.mean(values < 60) < 0.6:
        return
    near = model.context(p, bank, g, neighbours)
    if near is None:
        return
    for j, r in enumerate(bank):
        if r["source"] != "height" or r["edge"] != step["edge"]:
            continue
        x = r["x"]
        if (
            not model.evidence(x)
            or not model.physical(x)
            or x[64] < step["x"][64]
            or x[17] < step["x"][17]
        ):
            continue
        v = np.array(r["ring"])
        if (
            not np.allclose(v[[0, -1]], q[[0, -1]], atol=1e-4)
            or abs(np.linalg.norm(v[1] - v[0]) - h2) * g > 0.25
        ):
            continue
        if geo.clearance(p, v, g, near, seams) not in ("clear", "remote"):
            continue
        full = geo.join(p, r["edge"], v)
        if full is None or Polygon(v).difference(Polygon(q)).area > 1e-5:
            continue
        return dict(
            outline=list(full.exterior.coords),
            part=v.tolist(),
            review=True,
            level="unverified",
            source="straight alternative",
            index=j,
            shadow=float(np.mean(values < 60)),
        )


def propose(p, rgb, g, models, **context):
    """Add a second review option for a deep, dark spur. Preserve the frozen suggestion."""
    from . import roof_wall_agreement as previous

    for field in ("neighbours", "seams"):
        if context.get(field) is not None:
            context[field] = tuple(context[field])
    result = previous.propose(p, rgb, g, models, **context)
    pick = (result or {}).get("wallReview")
    if not pick or pick.get("source") != "step":
        return result
    z = geo.grid(
        rgb,
        g,
        context.get("surface"),
        context.get("origin", (0.0, 0.0)),
        context.get("spacing", 0.5),
    )
    # Only resample the step and its matching straight front. The original
    # proposal index is local to the larger colour and height bank.
    bank = geo.candidates(p, rgb, g, z, [], [])
    for i, b in enumerate(bank):
        if b["source"] == "step" and Polygon(b["ring"]).equals(Polygon(pick["part"])):
            alt = simpler(
                p,
                rgb,
                g,
                bank,
                dict(pick, index=i),
                context.get("neighbours"),
                context.get("seams", ()),
            )
            if alt:
                alt.pop("index")
                return dict(result, straightReview=alt)
            break
    return result
