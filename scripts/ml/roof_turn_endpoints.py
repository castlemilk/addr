"""Refine only the selected side, preserving every unrelated roof corner."""

import numpy as np
from shapely.geometry import Polygon

from .roof_association import in_frame
from .roof_step_chain import frame, join_sides, section


def hip_junctions(x, y, lines):
    """Two oblique seams ending at opposite ends of the same return.

    An extension backed by a long transverse wall stays locked. The
    other turn can move only if both hip endpoints and the eave agree.
    """
    width = np.ptp(lines[:, :, 0], axis=1)
    depth = np.ptp(lines[:, :, 1], axis=1)
    diagonals = lines[
        (np.hypot(width, depth) > 1.10) & (depth > 0.45 * width) & (width > 0.45 * depth)
    ]
    if not len(diagonals):
        return x
    out = x.copy()
    for j in range(2):
        if abs(y[j + 1] - y[j]) > 3:
            continue
        # In this directed frame, roof-side diagonals run inward (+y).
        ends = diagonals[np.arange(len(diagonals)), diagonals[:, :, 1].argmin(1)]
        pair = ends[(abs(ends[:, 1] - y[j]) < 0.32)]
        other = ends[(abs(ends[:, 1] - y[j + 1]) < 0.32)]
        anchors = []
        for a in pair:
            for b in other:
                where = (a[0] + b[0]) * 0.5
                if abs(a[0] - b[0]) > 0.28 or abs(where - x[j]) > 3.5:
                    continue
                outer = min(y[j], y[j + 1])
                eave = (abs(lines[:, :, 1] - outer).max(1) < 0.24) & (width > 1.5)
                if np.any(eave & (abs(lines[:, :, 0] - where).min(1) < 0.65)):
                    anchors.append(where)
        if len(anchors) == 1:
            out[j] = anchors[0]
    return out


def fit_runs(x, y, width, lines):
    """Locate short eave corners between consecutive visible segments."""
    xx = np.sort(lines[:, :, 0], axis=1)
    yy = lines[:, :, 1].mean(1)
    flat = np.ptp(lines[:, :, 1], axis=1) < 0.24
    spans = np.r_[0, x, width]
    fitted = y.copy()
    turns = x.copy()
    pieces = []
    for j, level in enumerate(y):
        lo, hi = spans[j : j + 2]
        span = np.ptp(np.clip(xx, lo, hi), axis=1)
        mask = flat & (abs(yy - level) < 0.24) & (span >= 0.65)
        if not mask.any():
            pieces.append(None)
            continue
        ids = np.flatnonzero(mask)
        # Use independent eave fragments. A line through either corner
        # is not evidence for its location.
        pieces.append((xx[ids, 0].min(), xx[ids, 1].max()))
        if span[ids].max() > 0.32 * (hi - lo):
            fitted[j] = np.average(yy[ids], weights=span[ids])
    if np.any(np.diff(fitted) * np.sign(np.diff(y)) < 0.24):
        fitted = y.copy()
    for j, at in enumerate(x):
        if pieces[j] is None or pieces[j + 1] is None:
            continue
        a, b = pieces[j][1], pieces[j + 1][0]
        delta = (b + a) * 0.5 - at
        if -0.10 <= b - a <= 1.0 and abs(delta) <= 0.55:
            turns[j] += delta
    return turns, fitted


def refine(ring, rgb, g, lines, poly, ev, pixels):
    if ev.get("continuous"):
        return poly, ev
    q, basis = frame(ring, g)
    ls = (lines - ring[0]) @ basis.T * g
    x = np.array(ev["changes"]) - ev.get("transverseM", 0.0)
    y = np.array(ev["levels"])
    if ev.get("extended"):
        x = hip_junctions(x, y, ls)
    elif min(ev["supported"][::2]) >= 0.28:
        x, y = fit_runs(x, y, q[1, 0], ls)
    y -= ev.get("registrationM", 0.0)
    # Apply a learned trim allowance only to unconfirmed cuts into the
    # existing footprint. Never expand the outer extent of a proposed wing.
    if not ev.get("extended") and min(ev["supported"][::2]) < 0.28:
        d = min(g * pixels, 0.30)
        for j in range(2):
            if min(y[j : j + 2]) < -2 * g or ev["supported"][2 * j + 1] > 0.55:
                continue
            direction = np.sign(y[j + 1] - y[j])
            # Keep a clear ledge where the turn meets the adjacent wall.
            available = np.diff(np.r_[0, x, q[1, 0]])[j + int(direction > 0)]
            x[j] += direction * min(d, max(0, available - 0.65))
        y -= np.minimum(d, np.maximum(y, 0.0) * 0.50)
    if min(np.sign(np.diff(ev["levels"])) * np.diff(y)) < 0.22:
        return poly, ev
    raw = join_sides(q, section(q[1, 0], x, y))
    if raw is None:
        return poly, ev
    coords = raw @ basis / g + ring[0]
    coords[6:] = ring[2:]
    if not in_frame(coords, rgb):
        return poly, ev
    result = Polygon(coords)
    if not result.is_valid or result.interiors:
        return poly, ev
    anchor = q[[-1, 2], 1]
    if (np.sign(anchor) * (anchor - y[[0, -1]]) < max(0.30, 2 * g)).any():
        return poly, ev
    p = Polygon(ring)
    add = result.difference(p).area * g * g
    cut = p.difference(result).area * g * g
    if max(add, cut) > 0.38 * p.area * g * g or min(add, cut) < 0.24 * max(add, cut):
        return poly, ev
    return result, dict(ev, finalTurns=x.tolist(), finalEaves=y.tolist(), addedM2=add, cutM2=cut)


def finish(p, rgb, g, items, model):
    """Return the selected outline in its original image coordinates."""
    from .roof_level_support import segments
    from .roof_turn_selection import select

    hit = select(items, model)
    if not hit:
        return
    poly, ev = hit
    a = np.asarray(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        a = a[::-1]
    tail = np.array(poly.exterior.coords[6:-1])
    for i in range(len(a)):
        ring = np.roll(a, -i, axis=0)
        if np.allclose(tail, ring[2:], rtol=0, atol=1.0e-5):
            return refine(ring, rgb, g, segments(rgb, g), poly, ev, model["pixels"])
    raise ValueError("A different corner would move")
