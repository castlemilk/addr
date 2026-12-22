"""Verify an extension against the other eaves and enforce a separate boundary."""

import numpy as np
from shapely.geometry import Polygon

from . import roof_lower_selection as engine
from .roof_footprint_parts import parallel_runs
from .roof_level_support import mag, sample, segments
from .roof_lower_sections import features, offers
from .roof_missing_wings import unit


def competing_edge(rgb, q, g):
    """Without full neighbour mapping, a dark channel prevents assigning the cover."""
    a, b, c, d = np.asarray(q)
    u = unit(d - a)
    v = unit(b - a)
    at = np.linspace(0.1, 0.9, 27)[:, None] * (d - a)

    def profile(origin, offsets):
        xy = (origin + at)[:, None] + v * offsets[:, None] / g
        return sample(rgb, xy).mean(2)

    seam = profile(a, np.arange(-0.5, 1.01, 0.125))
    if np.sum((seam < 0.20).mean(0) > 0.75) >= 4:
        return "obscured join"
    # Dark gap followed by a second long, parallel edge. The intervening
    # cover could belong to either building, even with excellent roof texture.
    width = mag(c - b) * g
    for lo, hi, dist in parallel_runs(segments(rgb, g), b, u, v, g):
        if not 0.5 <= dist <= 2 or min(hi, width) - max(lo, 0) < 0.5 * width:
            continue
        band = profile(b, np.array([-0.35, dist * 0.5, dist + 0.3]))
        if (
            np.mean((band[:, 1] < 0.3) & (band[:, 1] + 0.12 < np.minimum(band[:, 0], band[:, 2])))
            > 0.5
        ):
            return "opposing eave"


def clear_sides(q, other, g, clearance):
    """Only permit sub-pixel contact along the sides. Never trim around a building."""
    q = np.asarray(q)
    p = Polygon(q)
    close = [b for b in other if p.distance(b) * g <= clearance]
    if not close:
        return q
    if sum(p.intersection(b).area for b in close) * g * g > min(p.area * g * g * 0.01, 0.25):
        return
    u = unit(q[3] - q[0])
    span = mag(q[3] - q[0]) * g
    # Keep each side parallel to its original. Move in half-pixel increments.
    steps = np.arange(0, 0.5 + 1e-6, max(g / 2, 0.025))
    for total in range(1, 2 * len(steps) - 1):
        for i in range(max(0, total - len(steps) + 1), min(len(steps), total + 1)):
            a, b = steps[i], steps[total - i]
            if a + b > 0.15 * span or span - a - b < 2.1:
                continue
            smaller = q + np.array([a, a, -b, -b])[:, None] * u / g
            if all(Polygon(smaller).distance(n) * g > clearance for n in close):
                return smaller


def reviewed(
    p, edges, rings, z, g, model, x, get_rgb, *, neighbours=None, seams=(), incomplete=False
):
    """With sparse local inventory, still check the photo at both sides of the cover."""
    if not len(z) or not np.isfinite(z).all():
        return
    j = int(z.argmax())
    score = float(z[j])
    q = np.array(rings[j])
    if score <= model["mapped"]:
        return

    def hold(reason):
        return dict(score=score, index=j, deferred=reason)

    known = neighbours is not None and not incomplete
    if score <= model["aerial"]:
        if not known:
            return
        # Relax confidence only where all three exposed sides have line
        # support and the full classifier ensemble separately picks this span.
        vote = engine.rank(x, dict(model, method="joint"))
        if (
            min(x[j, 9], x[j, 17]) < 1 / 3
            or vote.argmax() != j
            or vote[j] <= model["stats"]["joint"]["mapped"]["cut"]
        ):
            return hold("weak returns or conflicting extents")
    moved = False
    if neighbours is not None:
        smaller = clear_sides(q, neighbours, g, model["clearance"])
        if smaller is None:
            return hold("neighbour")
        moved = not np.array_equal(q, smaller)
        if moved:
            rings = list(rings)
            rings[j] = smaller
    if not known:
        flag = competing_edge(get_rgb(), q, g)
        if flag:
            return hold(flag)
    pick = engine.decide(p, edges, rings, z, g, model, neighbours=neighbours, seams=seams)
    if pick and moved:
        pick["adjusted"] = True
    return pick


def propose(
    p,
    rgb,
    g,
    model,
    *,
    neighbours=None,
    seams=(),
    scope="footprint",
    protected=False,
    incomplete=False,
):
    if (
        protected
        or scope != "footprint"
        or not np.isfinite(g)
        or g <= 0
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
    ):
        return
    lines = segments(rgb, g)
    cs = offers(p, rgb, g, lines)
    if not cs:
        return
    x = features(rgb, g, cs, lines)
    return reviewed(
        p,
        [i for i, _, _ in cs],
        [q for _, q, _ in cs],
        engine.rank(x, model),
        g,
        model,
        x,
        lambda: rgb,
        neighbours=neighbours,
        seams=seams,
        incomplete=incomplete,
    )
