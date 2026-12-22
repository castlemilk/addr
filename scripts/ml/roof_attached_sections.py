"""Find a *section* beyond a terminal seam, retaining the original roof as a part.

The search starts from an exposed edge of a primary outline. A candidate needs
two returning eaves and a remote parallel run. The section can be wider than the
join, so a small connector need not determine the extent of the far roof.
All coordinates are native photo pixels, dimensions in metres.
"""

from dataclasses import dataclass

import numpy as np
from shapely.geometry import Polygon

from .roof_footprint_parts import describe, parallel_runs
from .roof_level_support import edge_support, mag, segments
from .roof_missing_wings import unit


@dataclass
class Section:
    edge: int
    strip: np.ndarray
    ring: np.ndarray
    support: list[float]
    contact: float
    depth: float


def returns(runs, depth, span, right):
    """Keep distinct eaves, including a wider rail beyond the join.

    The rail must start close to the base or it might be a different building.
    Count a paired fascia only once. Prefer the line that actually reaches the join.
    """
    x = runs[:, 2]
    pos = x - span if right else -x
    good = (
        (pos >= -0.50)
        & (pos <= min(7.0, 0.78 * span))
        & (runs[:, 0] < min(depth * 0.32, 1.25))
        & (runs[:, 1] > min(depth * 0.30, 1.8))
    )
    ends = []
    for i in np.flatnonzero(good):
        offset = 0.0 if pos[i] < 0.52 else pos[i]
        rail = span + offset if right else -offset
        if any(abs(t - rail) < 0.24 for t in ends):
            continue
        ends.append(rail)
    return ends


def from_edge(lines, edge, a, b, g, size, area):
    span = float(mag(b - a) * g)
    if not 3.0 <= span <= 32:
        return
    u = unit(b - a)
    v = u[::-1] * [1, -1]
    across = parallel_runs(lines, a, u, v, g)
    sides = parallel_runs(lines, a, v, u, g)
    # Far eaves can be interrupted or stepped. Require one substantial continuous run.
    seen = set()
    for x, y, depth in across:
        if not (2.5 <= depth <= 21 and min(span, y) - max(0, x) > span * 0.40):
            continue
        for lo in returns(sides, depth, span, False):
            for hi in returns(sides, depth, span, True):
                width = hi - lo
                if (
                    width > span * 1.8
                    or depth * width < 18
                    or depth * width > min(420, area * 1.15)
                    or x < lo - 1.2
                    or y > hi + 1.2
                ):
                    continue
                key = tuple(round(float(t) * 5) for t in (lo, hi, depth))
                if key in seen:
                    continue
                seen.add(key)
                start = a if lo == 0 else a + u * lo / g
                end = b if hi == span else b + u * (hi - span) / g
                strip = np.array([start, start + v * depth / g, end + v * depth / g, end])
                if np.min(strip) < 1 or (strip >= size - 1).any():
                    continue
                evidence = edge_support(lines, strip, g, tolerance_m=0.48)
                left, far, right, _ = evidence
                if (
                    min(left, right, far) < 0.30
                    or max(left, right) < 0.58
                    or left + right + far < 1.68
                ):
                    continue
                # Existing endpoints are literal members of the shared edge.
                path = [a]
                if lo:
                    path.append(start)
                path.extend(strip[1:3])
                if hi != span:
                    path.append(end)
                path.append(b)
                yield Section(edge, strip, np.array(path), evidence, span, float(depth))


def proposals(p, lines, g, size):
    if p.is_empty or not p.is_valid or p.geom_type != "Polygon" or p.interiors:
        return
    pts = np.asarray(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        pts = pts[::-1]
    for i, a in enumerate(pts):
        b = pts[(i + 1) % len(pts)]
        for section in from_edge(lines, i, a, b, g, np.asarray(size), p.area * g * g):
            part = Polygon(section.ring)
            if not part.is_valid or p.intersection(part).area > 1e-6:
                continue
            result = p.union(part)
            if result.geom_type != "Polygon" or result.interiors or not result.is_valid:
                continue
            yield section


def observe(p, rgb, g, lines=None):
    if lines is None:
        lines = segments(rgb, g)
    choices = list(proposals(p, lines, g, rgb.shape[:2][::-1]))
    if not choices:
        return [], None
    return choices, describe(rgb, g, [c.strip for c in choices], lines)
