"""Second look at simplified roof edges, without target side hints."""

import numpy as np
from shapely.geometry import Polygon

from .roof_association import in_frame
from .roof_level_support import segments
from .roof_step_chain import frame, join_sides, pixels, profiles, supported
from .roof_turns import WIDTH, Y, adjust, evidence, proposed, turn_fields


def fields(primary, net, chips):
    x = np.maximum(-16, np.log(profiles(primary, chips) + 1.0e-8))
    return turn_fields(net, chips, x)


def eligible(q):
    return 3.6 <= q[1, 0] <= 29 and join_sides(q, q[:2]) is not None


def offers(field):
    # Cheap screening before the full three-run search. The earlier
    # version rejected a side if even one of its two turns was small.
    return field[1].max() >= 0.42 and field[2].max() >= 0.33


def trace_long_return(q, ls, ev):
    """Follow a short apparent return only when a longer L is visible.

    The far end must lie on a real horizontal segment coming back to the
    existing side wall. A single long line could be a ridge or a fence.
    """
    from .roof_level_support import edge_support

    if min(ev["addedM2"], ev["cutM2"]) > 0.30 * max(ev["addedM2"], ev["cutM2"]):
        return
    turns = np.array(ev["changes"])
    y = np.array(ev["levels"])
    width = q[1, 0]
    found = []
    for end, side in [(0, 0), (-1, width)]:
        reach = abs(side - turns[end])
        if reach < 1.0:
            continue
        sign = np.sign(y[end] - y[1])
        vx = ls[:, :, 0].mean(1)
        vertical = (np.ptp(ls[:, :, 0], axis=1) < 0.32) & (abs(vx - turns[end]) < 0.42)
        lines = ls[vertical]
        if not len(lines):
            continue
        outer = (lines[:, :, 1] * sign).max(1) * sign
        for seg in lines[(outer - y[end]) * sign > 1.5]:
            far = seg[np.argmax(seg[:, 1] * sign), 1]
            # Require confirmation of the new corner by the return eave.
            a, b = sorted((side, turns[end]))
            span = np.ptp(ls[:, :, 0].clip(a, b), axis=1)
            mask = (abs(ls[:, :, 1] - far).max(1) < 0.34) & (span >= max(0.85, 0.32 * reach))
            if not mask.any():
                continue
            h = ls[np.argmax(span * mask)][:, 1].mean()
            x = seg[:, 0].mean()
            path = np.array([[side, h], [x, h], [x, y[1]]])
            ledge, wall = edge_support(ls, path, 1.0, tolerance_m=0.39)[:2]
            if wall < 0.70 or ledge < 0.32:
                continue
            levels = y.copy()
            levels[end] = h
            changes = turns.copy()
            changes[end] = x
            shift = float(np.average(levels, weights=np.diff(np.r_[0, changes, width])))
            if abs(shift) >= 0.45 * abs(ev["shift"]):
                continue
            found.append((wall + ledge, levels, changes, shift))
    if not found:
        return
    _, levels, changes, shift = max(found, key=lambda o: o[0])
    return dict(
        ev,
        levels=levels.tolist(),
        changes=changes.tolist(),
        span=float(np.ptp(levels)),
        shift=shift,
        extended=True,
    )


def geometry(q, ls, basis, o, g, rgb, p, field):
    """Rescore weak proposals, keeping single-level, single-side constraints."""
    from .roof_level_support import edge_support
    from .roof_step_chain import section

    # Keep the same neural hypothesis used by the previous fit. Apply the
    # new evidence checks below instead of discarding low second-turn gains.
    fit, _ = proposed(field, q, ls, basis, o, g, rgb, p, 0.0, inspect_fit=True)
    if not fit:
        return
    poly, ev = adjust(q, ls, basis, o, g, rgb, p, *fit)
    if ev["gain"] < 6 or min(ev["connections"]) < 0.2:
        return
    alt = trace_long_return(q, ls, ev) or continuous_chain(q, ls, ev)
    if alt:
        pts = section(q[1, 0], alt["changes"], alt["levels"])
        raw = join_sides(q, pts)
        if raw is not None:
            coords = raw @ basis / g + o
            grow = Polygon(coords)
            if grow.is_valid and in_frame(coords, rgb):
                poly = grow
                ev = alt
                ev.pop("registrationM", None)
                ev.pop("transverseM", None)
                ev["supported"] = list(edge_support(ls, pts, 1.0, tolerance_m=0.45)[:-1])
                ev.update(
                    addedM2=poly.difference(p).area * g * g, cutM2=p.difference(poly).area * g * g
                )
    # No taking a corner past its neighbour, creating slivers, or erasing a
    # different wing. All vertices except the two being replaced must survive.
    coords = (np.asarray(poly.exterior.coords[:-1]) - o) @ basis.T * g
    if len(coords) != len(q) + 4 or not np.allclose(coords[6:], q[2:]):
        return
    anchor = q[[-1, 2], 1]
    left = anchor - coords[[0, 5], 1]
    if (np.sign(anchor) * left < max(0.30, 2 * g)).any():
        return
    add, cut = ev["addedM2"], ev["cutM2"]
    if (
        max(add, cut) > 0.38 * p.area * g * g
        or min(add, cut) < 0.30
        or min(add, cut) < 0.24 * max(add, cut)
    ):
        return
    return poly, ev


def posterior(field, q, ev):
    """Estimate roof removed and background gained across the whole side.

    Integrate over the eave position distribution at each sample. Evaluate
    both moving ends separately so confidence at one end cannot hide an
    unsupported cut at the opposite corner.
    """
    width = q[1, 0]
    x = (np.arange(WIDTH) + 0.5) * width / WIDTH
    run = np.searchsorted(ev["changes"], x)
    y = np.array(ev["levels"])[run]
    prior = ev.get("registrationM", 0.0)
    h = field[0]
    support = (h * (abs(Y[:, None] - y) < 0.46)).sum(0)
    flat = (h * (abs(Y[:, None] - prior) < 0.46)).sum(0)
    change = y - prior
    # Positive y points into the outline. Intersect the strip being
    # changed with the predicted true roof in each depth hypothesis.
    out = {}
    for name, sign in [("add", -1.0), ("cut", 1.0)]:
        span = np.maximum(sign * change, 0.0)
        correct = (h * np.minimum(span, np.maximum(0, sign * (Y[:, None] - prior)))).sum(0)
        wrong = np.maximum(0, span - correct)
        out[name + "Mean"] = float(correct.sum() / max(0.01, span.sum()))
        out[name + "Peak"] = float(np.convolve(wrong, np.ones(5) / 5, "valid").max())
        out[name + "Risk"] = float(wrong.sum() * width / WIDTH)
    values = [float(support[run == j].mean()) for j in range(3)]
    out.update(
        ends=min(values[0], values[2]),
        inside=values[1],
        best=max(values),
        coverage=float(support.mean()),
        flat=float(flat.mean()),
        contrast=float((support - flat).mean()),
        least=min(out["cutMean"], out["addMean"]),
    )
    return out


def describe(field, p, rgb, g, a, lines):
    q, basis = frame(a, g)
    ls = (lines - a[0]) @ basis.T * g
    if not eligible(q) or not len(ls) or supported(q, ls) > 0.65:
        return
    result = geometry(q, ls, basis, a[0], g, rgb, p, field)
    if not result:
        return
    poly, ev = result
    f = evidence(q, ls, basis, a[0], g, rgb, ev)
    f.update(posterior(field, q, ev))
    f.update(attachment(q, ls, ev))
    f.update(
        width=q[1, 0],
        registered=abs(ev.get("registrationM", 0.0)),
        normal=float(supported(q, ls)),
        fraction=(ev["addedM2"] + ev["cutM2"]) / (p.area * g * g),
    )
    return poly, ev, {k: float(v) for k, v in f.items()}


def candidates(rows, primary, net):
    """Enumerate all eligible sides, using only the incoming polygon and photo."""
    pending = []
    results = [[] for _ in rows]

    def flush():
        if not pending:
            return
        all_fields = fields(primary, net, [z[2] for z in pending])
        for (i, a, _, lines), h in zip(pending, all_fields, strict=True):
            if not offers(h):
                continue
            p, rgb, g = rows[i]
            ans = describe(h, p, rgb, g, a, lines)
            if ans is None:
                continue
            shape, ev, f = ans
            results[i].append(dict(outline=list(shape.exterior.coords), evidence=ev, features=f))
        pending.clear()

    for i, (p, rgb, g) in enumerate(rows):
        if (
            p.geom_type != "Polygon"
            or not p.is_valid
            or p.is_empty
            or p.interiors
            or not np.isfinite(g)
            or g <= 0
        ):
            continue
        a = np.asarray(p.exterior.coords[:-1])
        if len(a) < 4 or not in_frame(a, rgb):
            continue
        if not p.exterior.is_ccw:
            a = a[::-1]
        lines = segments(rgb, g)
        if not len(lines):
            continue
        for j, o in enumerate(a):
            r = np.roll(a, -j, axis=0)
            q, basis = frame(r, g)
            if not eligible(q) or supported(q, (lines - o) @ basis.T * g) > 0.65:
                continue
            pending.append((i, r, pixels(rgb, g, r), lines))
            if len(pending) >= 48:
                flush()
    flush()
    return results


def continuous_chain(q, ls, ev):
    """Refit shallow steps to three consecutive visible fascia segments.

    Only use the segment ends when the neighbouring run independently
    terminates there. Do not snap to an isolated shadow or gutter.
    """
    from itertools import product

    width = q[1, 0]
    h = np.asarray(ev["levels"])
    if np.ptp(h) > 2.5:
        return
    xx = np.sort(ls[:, :, 0], axis=1).clip(0, width)
    yy = ls[:, :, 1].mean(1)
    strong = (np.ptp(ls[:, :, 1], axis=1) < 0.24) & (np.ptp(xx, axis=1) > 0.95)
    choices = [np.flatnonzero(strong & (abs(yy - y) < 0.32)) for y in h]
    best = None
    for i, j, k in product(*choices):
        if len({i, j, k}) < 3 or xx[i, 0] > 0.65 or xx[k, 1] < width - 0.65:
            continue
        gaps = abs(xx[[i, j], 1] - xx[[j, k], 0])
        if max(gaps) > 0.52:
            continue
        levels = yy[[i, j, k]]
        if min(np.diff(levels) * np.sign(h[-1] - h[0])) < 0.25:
            continue
        turns = (xx[[i, j], 1] + xx[[j, k], 0]) / 2
        if max(abs(turns - ev["changes"])) > width * 0.23:
            continue
        cover = 1 - (gaps.sum() + xx[i, 0] + width - xx[k, 1]) / width
        if cover < 0.88:
            continue
        score = cover - 0.2 * abs(levels - h).mean()
        if best is None or score > best[0]:
            best = (
                score,
                dict(
                    ev,
                    levels=levels.tolist(),
                    changes=turns.tolist(),
                    shift=float(np.average(levels, weights=np.diff(np.r_[0, turns, width]))),
                    span=float(np.ptp(levels)),
                    continuous=cover,
                ),
            )
    if best:
        return best[1]


def attachment(q, ls, ev):
    """Independent checks on the two old corners and the proposed endpoints."""
    from .roof_level_support import edge_support
    from .roof_step_chain import section

    width = q[1, 0]
    pts = section(width, ev["changes"], ev["levels"])
    sides = edge_support(ls, pts, 1.0, tolerance_m=0.36)[:-1]
    runs = np.diff(pts[:, 0])[::2]
    observed = np.array(sides[::2])
    heights = np.asarray(ev["levels"])
    legs = np.diff(heights)
    # A large new cut that leaves a tiny outer wall risks erasing its neighbour.
    signed = heights[[0, -1]] - ev.get("registrationM", 0.0)
    length = q[[-1, 2], 1]
    shrink = np.maximum(0, signed / length)
    trimmed = ev["cutM2"]
    added = ev["addedM2"]
    return dict(
        shortening=shrink.max(),
        endBalance=min(abs(signed)) / max(abs(signed)),
        wall=min(abs(length - signed)),
        coverageMin=min(observed),
        tiltGap=abs(added - trimmed) / width,
        settle=abs(ev["shift"] - ev.get("registrationM", 0.0)),
        strongTurn=max(abs(legs)),
        fullStep=(abs(legs) * np.maximum(sides[1::2], 0.01)).sum(),
        shortRun=runs.min() / width,
        centre=runs[1] / width,
        confirmed=np.mean(np.array(sides) > 0.5),
        continuous=ev.get("continuous", 0.0),
        extended=float(ev.get("extended", False)),
    )


PAIR_KEYS = (
    "gain",
    "weak",
    "relative",
    "tiltGap",
    "balance",
    "least",
    "height",
    "shortening",
    "matched",
)


def paired(f):
    """A broad training set for the two substantial turns classifier."""
    return (
        f["height"] >= 0.65
        and f["weak"] > 0.65
        and f["gain"] > 30
        and f["tiltGap"] < 0.35
        and f["shortening"] < 0.5
        and f["shortest"] >= 0.7
    )


def route(f):
    # Average improvement over the straight hypothesis must be material.
    if f["gain"] < WIDTH * 0.5:
        return
    if f["continuous"]:
        return "three measured runs"
    if f["extended"]:
        return "long return"
    if f["shortening"] >= 0.5:
        return
    # A small extra jog is often two nearby gutter lines. Demand distinct
    # support on each of the three runs before overruling a single return.
    if f["matched"] >= 0.28 and f["margin"] > 0:
        return "three supported runs"
    # Coarse step evidence can survive a tree or low contrast on one side.
    # Require average 40% measured eave coverage or one well seen return.
    if paired(f) and f["height"] >= 1.0 and (f["match"] >= 0.40 or f["corners"] > 0.70):
        return "paired returns"


def predict(f, head):
    z = np.asarray([f[k] for k in head["keys"]])
    scaled = np.clip((z - head["mean"]) / head["scale"], -head["clip"], head["clip"])
    return float(1 / (1 + np.exp(-np.dot(head["weights"], scaled) - head["bias"])))


def assess(f, model):
    reason = route(f)
    if not reason:
        return
    head = model["paired" if reason == "paired returns" else "whole"]
    # Three connected image segments give an independent observation.
    # Other weak turns must beat the calibration negatives.
    cutoff = head["measured"] if reason == "three measured runs" else head["threshold"]
    score = predict(f, head)
    if score > cutoff:
        return dict(route=reason, score=score, threshold=cutoff)


def select(items, model):
    """Keep the upstream footprint unless exactly one supported side passes."""
    accept = []
    for item in items:
        decision = assess(item["features"], model)
        if not decision:
            continue
        ev = dict(item["evidence"], **decision)
        accept.append((Polygon(item["outline"]), ev))
    return accept[0] if len(accept) == 1 else None
