"""Resolve whole-roof, single-eave and shared-boundary disagreements for review only."""

import numpy as np
from shapely import Polygon

from . import roof_eave_evidence as learned
from . import roof_photo_alignment as optical


def scope(p, near, g, trace=None):
    """Detect an adjoining mapped section. A visual trace may cover a different object."""
    adjacent = 0
    disputed = 0.0
    for neighbour in near:
        if p.distance(neighbour) * g > 0.15:
            continue
        seam = p.boundary.intersection(neighbour.boundary.buffer(0.18 / g)).length * g
        if seam < 2:
            continue
        adjacent += 1
        if trace is not None:
            disputed += trace.difference(p).intersection(neighbour).area * g**2
    return dict(
        adjoining=adjacent,
        otherM2=round(disputed, 2),
        scopeReview=bool(disputed > 1 and disputed > trace.area * g**2 * 0.05),
    )


def long_shift(box, g, rgb, colour, combined):
    """Take one second look for a long roof whose ends approach the search limit."""
    xy, n, lengths = box
    if max(lengths) / min(lengths) < 3 or "expected" not in colour or "expected" not in combined:
        return
    # Agreement on both axes, including the short ends. Do not extrapolate a
    # full movement based on the two long parallel colour bands alone.
    a, b = (np.array(mode["expected"]) for mode in (colour, combined))
    if max(abs(a - b)) > 0.4 or min(abs(a)) < 0.55 or max(abs(a)) < 1.7:
        return
    delta = np.linalg.lstsq(n, 0.5 * (a + b), rcond=None)[0]
    if np.linalg.norm(delta) > 3 or max(abs(n @ delta - a)) > 0.4:
        return
    candidate = Polygon(xy + delta / g)
    second = learned.frame(candidate, g, rgb.shape)
    if second is None:
        return
    raw = optical.scan(rgb, g, *second, np.zeros(2))
    measured = optical.inspect(raw, *second[1:])
    if measured["opposed"] and measured["sides"] == 4:
        return candidate


def decide(p, rgb, g, near, actions):
    """Keep both hypotheses until their final perimeter can be tested."""
    original = actions["parent"]
    current = actions["combined"]
    box = learned.frame(p, g, rgb.shape)
    if box is None or current["reason"] == "neighbour conflict":
        return current
    if original["status"] == "offset" and current["reason"] in (
        "competing translation",
        "opposite sides disagree",
    ):
        # The competing maxima at two sides can be unrelated. Verify the
        # complete previously supported translation at the actual destination.
        shifted = Polygon(original["proposal"])
        target = learned.frame(shifted, g, rgb.shape)
        if target is not None:
            support = []
            for frame in [box, target]:
                raw = optical.scan(rgb, g, *frame, np.zeros(2))
                support.append(optical.inspect(raw, *frame[1:]))
            before, after = support
            if (
                after["opposed"]
                and after["support"] >= 0.56
                and after["support"] - before["support"] >= 0.20
                and not any(
                    shifted.difference(p).intersection(q).area * g**2 > 0.01 for q in near
                )
            ):
                return dict(original, reason="confirmed opposing eaves")
    if current["status"] == "edge_fit" and "edge" in current:
        # A candidate supported along only one half of the edge can be a
        # different level. Inspect its two ends before accepting the extension.
        moved = Polygon(current["proposal"])
        target = learned.frame(moved, g, rgb.shape)
        if target is not None:
            raw = optical.scan(rgb, g, *target, np.zeros(2))
            points = raw[current["edge"], :, 28:33].max(1)
            if min(points[0], points[-1]) < 0.13 and (points > 0.19).sum() < 3:
                return dict(status="review", reason="one end unsupported", proposal=None)
    if current["status"] == "review" and original["status"] == "review":
        q = long_shift(box, g, rgb, actions["colour"], current)
        if q is not None:
            if any(q.difference(p).intersection(other).area * g**2 > 0.01 for other in near):
                return dict(status="review", reason="neighbour conflict", proposal=None)
            return dict(
                status="offset",
                reason="long roof, both ends supported",
                proposal=np.asarray(q.exterior.coords).tolist(),
            )
    return current
