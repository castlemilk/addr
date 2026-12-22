"""Measure typed roof length independently of how often a continuous line was split."""

import math
from itertools import pairwise

import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union

from ...reference_agreement import LINE_ANGLE_DEG, LINE_DISTANCE_M


def _segments(lines):
    geometries = [LineString(xy) for xy in lines if len(xy) >= 2]
    union = unary_union(geometries)
    parts = getattr(union, "geoms", (union,))
    segments = []
    for part in parts:
        if part.geom_type != "LineString":
            continue
        for a, b in pairwise(part.coords):
            edge = LineString([a, b])
            if edge.length > 1e-7:
                segments.append((edge, (np.asarray(b) - a) / edge.length))
    return segments


def coverage(reference_m, proposal_m):
    """Both inputs are one fold type in the same metric frame. Duplicate strokes count once."""
    reference, proposal = _segments(reference_m), _segments(proposal_m)
    angle = math.cos(math.radians(LINE_ANGLE_DEG))

    def supported(source, compare):
        total = sum(edge.length for edge, _ in source)
        matched = 0.0
        for edge, direction in source:
            neighbours = [
                other.buffer(LINE_DISTANCE_M, cap_style="flat")
                for other, axis in compare
                if abs(direction @ axis) >= angle and edge.distance(other) <= LINE_DISTANCE_M
            ]
            if neighbours:
                matched += edge.intersection(unary_union(neighbours)).length
        return {
            "totalM": total,
            "matchedM": matched,
            "fraction": matched / total if total else None,
        }

    return {"human": supported(reference, proposal), "proposed": supported(proposal, reference)}
