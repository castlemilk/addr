"""Verify a continuous roof around a corner, including a sloping side extension."""

import numpy as np
from shapely import Polygon

from . import roof_section_roles as roles
from .roof_oblique_eaves import samples
from .roof_return_fit import frame, tree_predict

WRAP = "corner return"
SLOPE = "sloping wing"


def independent(draft):
    """A compact one-bay cover beside a drive needs evidence of attachment."""
    if not draft or draft.get("source") != "section context" or draft.get("support") != roles.DRIVE:
        return False
    return (
        draft["wallContactM"] < 6
        and min(draft["edgeSupport"]) >= 0.70
        and draft["approach"] >= 0.65
        and draft["review"]
        and not draft["confirmed"]
    )


def possible(q, m, value, threshold):
    x = q["x"]
    if (
        value < threshold * 0.75
        or m["green"] > 0.20
        or m["gap"] > 0.05
        or m["contact"] < 0.60
        or m["step"] < 2
        or m["shared"] < 4
        or m["sides"][0] < 0.78
        or x[60] > 0.06
        or x[17] < 0.8
        or x[2] < 0.8
        or m["extraCorners"] > 4
    ):
        return False
    return (
        q["run"] >= 1.4
        and m["width"] >= 6
        and m["width"] >= m["depth"]
        and m["depth"] >= 2.3
        and max(m["sides"][1:]) >= 0.6
    )


def check_plane(p, q, m, z, g, value, threshold):
    """Use the plane on the additional surface, never extrapolate the pitch of the house."""
    a, u, v, span, (lo, hi, depth) = frame(p, q["edge"], q["part"], g)

    def patch(along, out):
        return samples(
            z, a + (np.array(along)[:, None, None] * u + np.array(out)[None, :, None] * v) / g
        )

    # Use the median normal profile across the full wing. Require the surface
    # to be present at both ends, even past the parent's re-entrant corner.
    ds = depth * np.linspace(0.23, 0.78, 13)
    side = patch(np.linspace(lo + 0.45, hi - 0.45, 25), ds)
    slope, intercept = np.polyfit(ds, np.median(side, axis=0), 1)
    err = abs(side - (intercept + slope * ds))
    supported = (err < 0.27).mean(1)
    if (
        np.median(err) > 0.12
        or min(supported[:4].mean(), supported[-4:].mean()) < 0.74
        or supported.mean() < 0.85
    ):
        return
    # A small pitch can resemble a broken join when the lower edge is
    # compared to a constant height. Subtract slope before looking for gaps.
    xs = np.linspace(max(lo, 0) + 0.35, min(hi, span) - 0.35, 21)
    offsets = np.arange(-0.875, 1.01, 0.125)
    join = patch(xs, offsets) - (intercept + slope * offsets)
    single = (join[:, 0] > 0.9) & (join[:, 5:].min(1) > -0.45) & (abs(join[:, -1]) < 0.42)
    if single.mean() < 0.80:
        return
    if (
        -0.65 < slope < -0.17
        and min(m["sides"]) >= 0.6
        and m["shared"] >= 0.55 * m["width"]
        and m["width"] > 1.6 * depth
        and m["width"] >= 7.5
        and m["rise"] > 1.4
    ):
        return SLOPE, float(slope), float(supported.mean())
    if value < threshold or abs(slope) > 0.12 or min(m["edge"]) < 0.13 or m["flat"] < 0.90:
        return
    # At a wrapped corner the apparent missing end is a perpendicular
    # return of the same plane. Verify continuity along the second wall.
    left = lo < 0
    over = -lo if left else hi - span
    if over < 1.4 or min(m["sides"][1:]) > 0.55:
        return
    sign = -1 if left else 1
    end = 0 if left else span
    ds = np.linspace(-2.5, -0.50, 9)
    inner = patch(end - sign * np.linspace(0.65, 1.25, 5), ds)
    turn = patch(end + sign * np.linspace(0.75, over - 0.45, 7), ds)
    if (
        (inner - intercept > 1).mean() >= 0.8
        and (abs(turn - intercept) < 0.42).mean() >= 0.80
        and m["edge"][0] >= 0.18
    ):
        return WRAP, float(slope), float(supported.mean())


def refine(p, g, draft, question, rows, obs, values, threshold, get_z, separate=()):
    if independent(draft):
        return None, dict(
            review=True,
            confirmed=False,
            relation="unresolved",
            edge=draft["edge"],
            part=draft["part"],
            score=draft["score"],
            possibleUse="garage or carport",
            reason="verify single-bay attachment",
        )
    if draft:
        return draft, question
    options = []
    z = None
    for q, m, value in zip(rows, obs, values, strict=True):
        if not possible(q, m, value, threshold):
            continue
        if z is None:
            z = get_z()
            if z is None:
                return draft, question
        fit = check_plane(p, q, m, z, g, value, threshold)
        if not fit:
            continue
        pair = roles.shape(p, q, m, g)
        if not pair:
            continue
        role, slope, support = fit
        full, part = pair
        if separate:
            if len(separate) != 1 or not (
                separate[0].get("strong")
                and separate[0].get("review")
                and separate[0].get("edge") == q["edge"]
            ):
                continue
            old = Polygon(separate[0]["part"])
            if part.intersection(old).area < 0.80 * old.area:
                continue
        options.append(
            dict(
                review=True,
                confirmed=False,
                source="section plane",
                support=role,
                level="unverified",
                edge=q["edge"],
                part=list(part.exterior.coords),
                outline=list(full.exterior.coords),
                possibleUse=roles.hint(m),
                score=float(value),
                slope=slope,
                planeSupport=support,
                cornerCutsM=m["cuts"],
                wallContactM=m["shared"],
            )
        )
    if len(options) == 1:
        return options[0], None
    return draft, question


def propose(p, rgb, g, models, **kw):
    """One shared selection path for replay and live review. No edits to accepted roofs."""
    base, weights, threshold = models
    for name in ("neighbours", "seams"):
        if kw.get(name) is not None:
            kw[name] = tuple(kw[name])
    result = roles.previous.propose(p, rgb, g, base, **kw)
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
                "sectionReview",
            )
        )
    ):
        return result
    runs = roles.previous.rank.runs
    z = runs.wall.grid(rgb, g, kw["surface"], kw.get("origin", (0.0, 0.0)), kw.get("spacing", 0.5))
    rows = runs.candidates(p, rgb, g, z, kw["neighbours"], kw.get("seams") or ())
    if not rows:
        return result
    obs = roles.context.evidence(p, rgb, g, z, rows)
    x = np.array([roles.features(p, q, m, g) for q, m in zip(rows, obs, strict=True)], "f4")
    values = tree_predict(x, weights)
    separate = result.get("separateCovers", ())
    result_pair = (None, None) if separate else roles.decide(p, g, rows, obs, values, threshold)
    draft, question = refine(p, g, *result_pair, rows, obs, values, threshold, lambda: z, separate)
    if draft:
        out = dict(result, footprintReview=draft)
        if separate:
            out["supportingCovers"] = out.pop("separateCovers")
        return out
    if question:
        return dict(result, sectionReview=question)
    return result
