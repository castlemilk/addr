"""Test two independent decisions. Existing roof coordinates never receive a global shift."""

import numpy as np
from shapely import Polygon

from .. import roof_photo_alignment as align
from ..roof_eave_layers import ccw, mag, unit
from . import train_eave_shadow_join as fit
from .collect_eave_shadow_join import model, old


def shadow_decision(details):
    return details["context"] < 0.5 and details["geometry"] < 0.1 and details["drop"] > 0.8


def seam(rgb, p, g, record, heads):
    """Record scored choices for review. Never copy a test label or displace the building."""
    before = record["after"]
    out = dict(
        code=record["code"],
        sha=record["sha"],
        g=g,
        route="unchanged",
        veto=False,
        geometry=False,
        context=False,
    )
    if before.get("route") != "split" or not record.get("probe"):
        return out
    if rgb is None or not np.isfinite(g) or g <= 0:
        return dict(out, route="no photo")
    shape = old.archive.prior.visible_shell(p)
    if shape is None:
        return dict(out, route="ambiguous exterior")
    target = Polygon(before["cover"])
    items = [
        z
        for z in old.infer.geom.splits(shape, g)
        if z.patch.symmetric_difference(target).area * g * g < 0.01
    ]
    if not items:
        return dict(out, route="different proposal")
    # Symmetric constructions can yield the same patch twice. Require the identical contact.
    line = items[0].arc[[0, -1]]
    if any(not np.allclose(line, z.arc[[0, -1]], atol=1e-5, rtol=0) for z in items[1:]):
        return dict(out, route="ambiguous join")
    base = old.infer.model.sections(rgb, g, items[:1])
    detail = model.context(rgb, g, line[None])
    if detail[0, -1] > 0:
        return dict(out, route="clipped")
    evidence = {
        k: float(v[0]) for k, v in fit.infer(heads, np.column_stack([base, detail])).items()
    }
    evidence.update(drop=float(detail[0, 4]), ends=[float(detail[0, i]) for i in (14, 24)])
    veto = shadow_decision(evidence)
    return dict(
        out,
        route="continuous, review join" if veto else "retain level",
        veto=veto,
        geometry=evidence["geometry"] < 0.1,
        context=evidence["context"] < 0.5,
        evidence=evidence,
        line=line.tolist(),
    )


def step(p, prior, g):
    """Recover the two axes of a single rectangular recess in a previously full corner."""
    if not all(
        isinstance(o, Polygon) and o.is_valid and not o.is_empty and not o.interiors
        for o in (p, prior)
    ):
        return
    a, b = ccw(prior), ccw(p)
    if len(b) != len(a) + 2 or p.difference(prior).area * g**2 > 0.001:
        return
    missing = mag(a[:, None] - b).min(axis=1) * g > 0.02
    if missing.sum() != 1:
        return
    i = int(np.argmax(missing))
    c = a[i]
    uv = unit(a[[(i - 1) % len(a), (i + 1) % len(a)]] - c)
    if abs(uv[0] @ uv[1]) > 0.055:
        return
    corners = b[mag(b[:, None] - a).min(axis=1) * g > 0.02]
    if len(corners) != 3:
        return
    pts = (corners - c) @ np.linalg.inv(uv) * g
    size = pts.max(axis=0)
    order = size.argsort()
    short, long = size[order]
    if not (0.5 < short < 2.8 and 2.2 < long < 8 and long > 1.6 * short):
        return
    v, u = uv[order]
    ideal = c + np.stack([u * long, u * long + v * short, v * short]) / g
    if (mag(corners[:, None] - ideal).min(axis=1) * g > 0.03).any():
        return
    filled = Polygon([c, *ideal])
    if prior.difference(p).symmetric_difference(filled).area * g * g > 0.01:
        return
    return c, u, v, float(long), float(short)


def proposed(p, base, guide, g):
    if guide is None or not guide.is_valid or guide.is_empty or guide.interiors:
        return
    box = step(p, base, g)
    if box is None:
        return
    c, u, v, long, short = box
    # Fit the two ends of the longest edge from an independent early detector contour.
    uv = np.linalg.inv(np.stack([u, v]))
    measured = (ccw(guide) - c) @ uv * g
    choices = []
    for a, b in zip(measured, np.roll(measured, -1, axis=0), strict=True):
        start, end = sorted([a, b], key=lambda pt: pt[0])
        if abs(start[0]) > 0.26 or abs(end[0] - long) > 0.37 or end[0] - start[0] < 0.8 * long:
            continue
        off = np.array([start[1], end[1]]) - short
        if min(off) < 0.13 or max(off) > 0.62 or np.ptp(off) > 0.32:
            continue
        choices.append(float(np.mean(off)))
    if len(choices) != 1:
        return
    delta = choices[0]
    xy = ccw(p)
    rel = (xy - c) @ uv * g
    moving = (
        (np.abs(rel[:, 1] - short) < 0.03) & (rel[:, 0] >= -0.03) & (rel[:, 0] <= long + 0.03)
    )
    if moving.sum() != 2:
        return
    xy[moving] += delta * v / g
    q = Polygon(xy)
    if not q.is_valid or q.is_empty or q.difference(p).area * g * g > 0.001:
        return
    cut = p.difference(q)
    if (
        cut.area > 0.035 * p.area
        or cut.area * g * g > 2.8
        or cut.intersection(guide).area > 0.12 * cut.area
    ):
        return
    line = c + np.array([short * v, short * v + u * long]) / g
    return q, line, v, delta


def support(p, rgb, g, line, v, delta):
    # A displacement is used only to sample local evidence. Coordinates stay fixed.
    _, n, lengths, _, a, off, margin, spread = align.diagnostics(p, rgb, g)
    stable = (a["profile"] > 0.27) & (lengths > 1.35)
    both = bool(np.any((np.abs(n @ n.T) < 0.4) & stable[:, None] & stable[None, :]))
    length = mag(line[1] - line[0]) * g
    raw = align.scan(rgb, g, line, v[None], np.array([length]), off)[0]
    band = np.abs(align.PROBES - delta) < 0.14
    strength = raw[:, band].max(axis=1)
    here = raw[:, 30]
    # Require evidence along the run, including both ends. Refuse a lone dark notch.
    correct = bool(
        both
        and spread < 0.60
        and margin > 0.035
        and strength.min() >= 0.46
        and np.mean(strength - here) > 0.14
        and strength.mean() > 0.7
    )
    return dict(
        offset=off.round(3).tolist(),
        delta=round(delta, 3),
        spread=round(float(spread), 3),
        both=both,
        margin=round(float(margin), 4),
        new=strength.tolist(),
        old=here.tolist(),
        correct=correct,
    )


def perimeter(r, base, guide, rgb):
    out = dict(
        code=r["code"],
        sha=r["sha"],
        g=r["g"],
        frame=r["frame"],
        pad=r["pad"],
        before=r["after"],
        holes=r["holes"],
        after=r["after"],
        route="no matching step",
    )
    if rgb is None or not np.isfinite(r["g"]) or r["g"] <= 0 or r["frame"] == "unavailable":
        return dict(out, route="no photo fit")
    if r["levels"]["route"] == "split" or r["route"] == "open return":
        return dict(out, route="preserve repair")
    p = Polygon(out["before"], out["holes"])
    option = proposed(p, base, guide, r["g"])
    if option is None:
        return out
    q, line, v, d = option
    info = support(p, rgb, r["g"], line, v, d)
    draft = old.archive.prior.engine.coords(q)
    out.update(evidence=info, draft=draft, route="review step")
    if info["correct"]:
        out.update(after=draft, route="supported step")
    return out
