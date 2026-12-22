"""A roof-shaped patch, likely purpose and structural connection are separate decisions."""

import numpy as np
from shapely import Polygon

from . import roof_wall_sections as wall
from .roof_return_fit import tree_predict
from .roof_wall_detector import context

PHOTO = slice(189, 233)


def score(x, models):
    from .training.fit_cover_roles import infer

    if not len(x):
        return np.empty((0, 4))
    return np.column_stack([infer(x, models[0]), tree_predict(x[:, PHOTO], models[1])])


def evidence(p, bank, g, neighbours, old, indices, x, v, seams=()):
    """Expose identifiable surfaces even when there is no case for a new join."""
    if (
        not old
        or old.get("accepted")
        or old.get("pick")
        or old.get("action") not in ("abstain", "neighbour", "check", "prior draft")
        or not len(indices)
    ):
        return []
    local = context(p, bank, g, neighbours)
    if local is None:
        return []
    keep = []
    for j, f, (whole, wing, quality, opened) in zip(indices, x, v, strict=True):
        row = bank[j]
        q = row["ring"]
        if (
            max(whole, wing, quality) < 0.015
            or not np.isfinite(f).all()
            or not np.isfinite([whole, wing, quality, opened]).all()
        ):
            continue
        patch = Polygon(q)
        if not patch.is_valid or patch.is_empty:
            continue
        clearance = wall.clearance(p, q, g, local, seams)
        if clearance != "clear" or wall.join(p, row["edge"], q) is None:
            continue
        # A model lookup does not overrule a surface which the parent deferred.
        draft = old.get("separate")
        if draft:
            if (
                old.get("hold") != "below acceptance"
                or draft.get("level") != "unverified"
                or not draft.get("review")
                or not draft.get("part")
            ):
                continue
            prev = Polygon(draft["part"])
            if not prev.is_valid or patch.intersection(prev).area < 0.8 * max(
                prev.area, patch.area
            ):
                continue
        small, large, area = f[PHOTO][:3]
        modest = 9 <= area <= 115 and small >= 1.9
        # These are observable shapes. A possible use is deliberately not a class label.
        role = "short cover" if f[74] < 3.35 and f[72] > 1.4 * f[74] else "deep extension"
        if f[65] > 0.38 or f[66] < 1.15 or f[64] < 0.44:
            role = "unresolved surface"
        if f[60] > 0.20:
            role = "possible gap"
        keep.append(
            dict(
                index=int(j),
                source=row["source"],
                edge=row["edge"],
                part=q,
                role=role,
                review=True,
                level="unverified",
                clearance=clearance,
                area=float(patch.area * g * g),
                width=float(f[72]),
                depth=float(f[74]),
                canopyScore=float(opened) if modest else None,
                drive=float(f[PHOTO][19]),
                garden=float(f[PHOTO][31]),
                wing=float(wing),
                whole=float(whole),
                quality=float(quality),
                strong=bool(
                    f[2] >= 0.47
                    and f[60] < 0.18
                    and f[65] < 0.38
                    and f[66] >= 1.10
                    and f[69] - f[67] >= 0.75
                ),
                contact=float(f[2]),
                stepOffset=float(f[91]),
                stepSpread=float(f[92]),
                alignedFraction=float(f[127]),
                darkSeam=float(f[180]),
                wallEnd=float(f[184]),
                eave=float(f[17]),
                returns=float(f[47]),
                flatness=float(f[64]),
                height=float(f[66]),
                span=float(f[78]),
                gap=float(f[60]),
                alt=float(f[233]),
                shadow=float(f[PHOTO][6]),
            )
        )
    return keep
