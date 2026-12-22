"""Check a stepped, fitted roof for a pair of corresponding end offsets. Draft only."""

from dataclasses import dataclass

import numpy as np
from shapely import Polygon
from shapely.geometry.polygon import orient

from .roof_visible_eaves import norm, traces


@dataclass
class Step:
    edge: int
    end: int
    shift: np.ndarray
    where: np.ndarray
    support: float
    gain: float
    visibility: float
    normal: np.ndarray


def evidence(points, rgb, g, model):
    radius = int(np.ceil(1.6 / g))
    for i, a in enumerate(points):
        side = points[(i + 1) % len(points)] - a
        size = norm(side)
        if size * g < 6:
            continue
        n = np.array([side[1], -side[0]]) / size
        steps = round(size * g / 0.26)
        centres = a[None, :] + ((np.arange(steps) + 0.5) / steps)[:, None] * side
        ss, rr = traces(rgb, g, centres, np.tile(n, (steps, 1)), model, radius)
        for end in [0, 1]:
            s, r = (ss, rr) if not end else (ss[::-1], rr[::-1])
            best = None
            for j in range(8, steps // 2):
                profile = s[:j].mean(0)
                k = int(np.argmax(profile[3:-3])) + 3
                gain = profile[k] - profile[radius]
                if (
                    abs(k - radius) * g < 0.45
                    or profile[k] < 0.54
                    or gain < 0.2
                    or s[j:, radius].mean() < 0.52
                    or (s[:j, k] > s[:j, radius]).mean() < 0.72
                ):
                    continue
                pt = a + side * (1 - j / steps if end else j / steps)
                opt = Step(
                    i,
                    end,
                    n * (k - radius),
                    pt,
                    float(profile[k]),
                    float(gain * j),
                    float(r[:j].mean()),
                    n,
                )
                if best is None or opt.gain > best.gain:
                    best = opt
            if best:
                yield best


def paired(p, rgb, g, model, neighbours=()):
    pts = np.asarray(orient(p).exterior.coords)[:-1]
    if len(pts) < 6:
        return p, []
    options = list(evidence(pts, rgb, g, model))
    pairs = []
    for a in options:
        for b in options:
            if (
                a.edge < b.edge
                and a.end == b.end
                and a.normal @ b.normal < -0.9999
                and norm(a.shift - b.shift) * g <= max(0.30, 2 * g)
                and max(a.visibility, b.visibility) > 0.75
                and min(a.visibility, b.visibility) > 0.15
            ):
                pairs.append([a, b])
    if not pairs:
        return p, []
    pair = max(pairs, key=lambda v: min(c.gain for c in v))
    at = pts.copy()
    breaks = {}
    # One shared displacement. Never let the more occluded edge dictate both offsets.
    offset = np.average([c.shift for c in pair], axis=0, weights=[c.visibility for c in pair])
    for c in pair:
        at[(c.edge + c.end) % len(pts)] += offset
        mid = [c.where + offset, c.where]
        breaks[c.edge] = mid[::-1] if c.end else mid
    q = Polygon([v for i, u in enumerate(at) for v in (u, *breaks.get(i, ()))], p.interiors)
    if (
        not q.is_valid
        or q.symmetric_difference(p).area > 0.12 * p.area
        or any((q - p).intersection(k).area > 1e-6 for k in neighbours)
    ):
        return p, []
    return q, [
        dict(
            edge=c.edge,
            visibility=c.visibility,
            strength=c.support,
            offset=float(norm(offset) * g),
            location=c.where.tolist(),
        )
        for c in pair
    ]
