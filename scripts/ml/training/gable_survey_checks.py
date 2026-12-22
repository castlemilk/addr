"""Read the later-flight crest and step across a pair of independently traced gable ends."""

from itertools import combinations

import numpy as np
from shapely.geometry import LineString

from .. import roof_line_continuity as geometry


def crest_stations(points, line):
    """Measure the crest against both flanks at five photographed positions."""
    axis, length = geometry.unit(line)
    n = geometry.perpendicular(axis)
    along = (points[:, :2] - line[0]) @ axis
    across = (points[:, :2] - line[0]) @ n
    readings = []
    for s in np.linspace(0.14, 0.86, 5) * length:
        strip = abs(along - s) <= min(0.70, 0.13 * length)
        heights = []
        for lo, hi in ((-1.45, -0.80), (-0.24, 0.24), (0.80, 1.45)):
            z = points[strip & (across >= lo) & (across <= hi), 2]
            if len(z) < 2:
                break
            heights.append(float(np.median(z)))
        if len(heights) == 3 and heights[1] - max(heights[0], heights[2]) >= 0.105:
            readings.append((float(s), heights[1]))
    grades = [
        (b[1] - a[1]) / (b[0] - a[0])
        for a, b in combinations(readings, 2)
        if b[0] - a[0] > length * 0.26
    ]
    stable = bool(len(readings) >= 3 and grades and abs(np.median(grades)) <= 0.105)
    return dict(verified=stable, stations=len(readings))


def step_stations(points, edge, axis):
    # At a true step the approach on each roof is approximately level along its
    # ridge, but the heights jump across the edge. A continuous trough slopes into it.
    normal = geometry.perpendicular(axis)
    span = abs((edge[1] - edge[0]) @ normal)
    best = []
    for shift in (0, -0.25, 0.25, -0.5, 0.5):
        jumps = []
        for t in (0.12, 0.31, 0.5, 0.69, 0.88):
            centre = edge[0] + t * (edge[1] - edge[0]) + shift * axis
            xy = points[:, :2] - centre
            near = abs(xy @ normal) <= min(0.30, 0.22 * span)
            s = xy @ axis
            heights = []
            for low, high in ((-1.8, -1.05), (-0.87, -0.16), (0.16, 0.87), (1.05, 1.8)):
                z = points[near & (s >= low) & (s <= high), 2]
                if len(z) < 2:
                    break
                heights.append(float(np.median(z)))
            if (
                len(heights) == 4
                and abs(heights[0] - heights[1]) <= 0.14
                and abs(heights[2] - heights[3]) <= 0.14
                and abs(heights[2] - heights[1]) >= 0.19
            ):
                jumps.append((round(t * span, 3), round(heights[2] - heights[1], 3)))
        if len(jumps) > len(best) and len(jumps) >= 2 and jumps[-1][0] - jumps[0][0] >= 0.48:
            best = jumps
    return best


def blind_join(a, b, points):
    u, _ = geometry.unit(a)
    v, _ = geometry.unit(b)
    n = geometry.perpendicular(u)
    edge = np.array([a[1], b[0]])
    result = dict(edge=edge.tolist(), verified=False, crests=[False, False], jumps=[])
    separation = edge[1] - edge[0]
    if (
        u @ v < 0.94
        or abs(separation @ n) < 0.60
        or abs(separation @ u) > max(1.4, 0.60 * abs(separation @ n))
    ):
        return result
    # One common photographic-to-survey shift, limited to 0.5 m for the pair.
    for offset in (0, -0.25, 0.25, -0.5, 0.5):
        delta = offset * n
        crests = [crest_stations(points, line + delta) for line in (a, b)]
        if not all(c["verified"] for c in crests):
            continue
        result.update(
            crests=[True, True], crestStations=[c["stations"] for c in crests], offsetM=offset
        )
        jumps = step_stations(points, edge + delta, (u + v) / np.linalg.norm(u + v))
        if jumps:
            result.update(verified=True, jumps=jumps)
            break
    return result


def on_join(points, edge, g):
    p, q = np.asarray(points) * g, np.asarray(edge) * g
    a, length = geometry.unit(p)
    b, width = geometry.unit(q)
    if abs(a @ b) < 0.76:
        return False
    overlap = LineString(p).intersection(LineString(q).buffer(0.68, cap_style="round")).length
    return overlap >= max(0.72, 0.46 * length, 0.45 * min(width, length))
