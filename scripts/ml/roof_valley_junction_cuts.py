"""Find three-way valley junctions from an independently observed crossing roof edge."""

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from . import roof_segment_model as segment
from .direct_valleys import roof_chip
from .valley_edge_junction import optical


def image_edges(im, roof, g):
    chip, origin, step = roof_chip(im, roof, g)
    seg, _ = optical(chip, g * step)
    return seg * step + origin


def supports(graph, earlier, optical_edges, g):
    # Prefer a ridge or hip estimated by a fold model over a generic image edge.
    lines = [
        np.asarray(r["points"], float)
        for drawing in (graph, earlier)
        for r in drawing["lines"]
        if r["kind"] in ("ridge", "hip")
    ]
    n = len(lines)
    lines.extend(optical_edges)
    p = np.asarray(lines, float).reshape(-1, 2, 2)
    d = p[:, 1] - p[:, 0]
    length = np.linalg.norm(d, axis=1)
    return p, d / np.maximum(1e-8, length[:, None]), length, np.arange(len(p)) < n


def candidate(face, seed, proof, g, limit):
    lines, axes, length, typed = proof
    if not len(lines):
        return
    seed = np.asarray(seed, float)
    for root, tip in (seed, seed[::-1]):
        tpoint = Point(tip)
        if not face.contains(tpoint) or face.boundary.distance(tpoint) * g < 0.42:
            continue
        v = tip - root
        size = np.linalg.norm(v)
        if size * g < 1.0:
            continue
        v /= size
        # Find the eave or existing boundary reached along the observed valley.
        extension = LineString((tip, tip - v * limit))
        rim = face.boundary.intersection(extension)
        stops = np.asarray(shapely.get_coordinates(rim)).reshape(-1, 2)
        if not len(stops):
            continue
        start = stops[np.argmin(np.linalg.norm(stops - tip, axis=1))]
        if np.linalg.norm(start - root) * g > min(2.2, 0.50 * size * g + 0.22):
            continue
        dist = tip - lines[:, 0]
        pos = np.einsum("ij,ij->i", dist, axes)
        sep = np.linalg.norm(dist - pos[:, None] * axes, axis=1) * g
        over = np.maximum(0, np.maximum(-pos, pos - length)) * g
        valid = (
            (sep < np.where(typed, 1.05, 0.60))
            & (over < np.where(typed, 1.45, 0.80))
            & (abs(axes @ v) < 0.91)
        )
        ranks = sep + 0.6 * over - 0.30 * typed - 0.018 * np.minimum(10, length * g)
        for j in np.flatnonzero(valid)[np.argsort(ranks[valid])[:3]]:
            u = axes[j]
            # Project onto the independent edge, keeping an image-supported junction.
            cross = lines[j, 0] + pos[j] * u
            if not face.contains(Point(cross)):
                continue
            bar = LineString((cross - u * limit, cross + u * limit))
            for piece in segment.pieces(face.intersection(bar)):
                if piece.distance(Point(cross)) * g > 0.012:
                    continue
                bar_ends = np.asarray([piece.coords[0], piece.coords[-1]])
                arms = np.linalg.norm(bar_ends - cross, axis=1) * g
                cut = np.stack((start, cross))
                cut_length = np.linalg.norm(cross - start) * g
                if min(arms) < 0.65 or max(arms) > 20 or not 0.95 < cut_length < 18:
                    continue
                if not face.buffer(0.005 / g).covers(LineString(cut)):
                    continue
                if min(np.linalg.norm(bar_ends - start, axis=1)) * g < 0.45:
                    continue
                # The observed cross-edge must support a material part of the proposed junction.
                if length[j] * g < max(0.9, 0.13 * sum(arms)):
                    continue
                yield (
                    cut,
                    bar_ends,
                    [
                        float(typed[j]),
                        float(sep[j]),
                        float(over[j]),
                        float(min(1, length[j] * g / sum(arms))),
                    ],
                )


def arm_support(a, b, proof, g):
    lines, axes, lengths, typed = proof
    delta = b - a
    length = np.linalg.norm(delta)
    if length * g < 0.65 or not len(lines):
        return 0.0
    u = delta / length
    cos = abs(axes @ u)
    coords = (lines - a) @ u
    share = np.maximum(0, np.minimum(length, coords.max(1)) - np.maximum(0, coords.min(1))) / length
    sep = abs((lines - a) @ np.array([-u[1], u[0]])).mean(1) * g
    return float(np.max(share * cos**12 * np.exp(-(sep**2) / 0.68) * np.where(typed, 1, 0.80)))


def corners_at_endpoint(face, seed, proof, g, edges):
    """Close a valley picked by the earlier RGB detector with two roof-corner arms."""
    p = np.asarray(seed, float)
    length = np.linalg.norm(p[1] - p[0])
    if not 0.95 <= length * g <= 20 or face.intersection(LineString(p)).length < 0.79 * length:
        return
    corners = np.asarray(face.exterior.coords[:-1])
    shape = face.buffer(0.004 / g)

    def anchors(pt):
        rim = face.boundary.interpolate(face.boundary.project(Point(pt)))
        found = {}
        for end in (
            np.asarray(rim.coords[0]),
            *corners[np.argsort(np.linalg.norm(corners - pt, axis=1))[:3]],
        ):
            distance = np.linalg.norm(end - pt) * g
            if distance > 1.15 or any(
                edge.distance(Point(end)) * g < 0.025
                and min(edge.project(Point(end)), edge.length - edge.project(Point(end))) * g > 0.03
                for edge in edges
            ):
                continue
            found.setdefault(tuple(np.round(end, 5)), (end, distance))
        return sorted(found.values(), key=lambda v: v[1])[:2]

    for root, tip in (p, p[::-1]):
        starts = anchors(root)
        if not starts:
            continue
        ends = anchors(tip)
        for start, ds in starts:
            for end, de in ends:
                cut = np.stack((start, end))
                line = LineString(cut)
                if (
                    line.length * g >= 0.8
                    and shape.covers(line)
                    and face.boundary.distance(line.interpolate(0.5, normalized=True)) * g > 0.18
                ):
                    yield cut, None, [0.0, ds, de, 0.0]
            if (
                not face.contains(Point(tip))
                or face.boundary.distance(Point(tip)) * g < 0.25
                or not shape.covers(LineString((start, tip)))
            ):
                continue
            root_axis = start - tip
            if np.linalg.norm(root_axis) * g < 0.8:
                continue
            root_axis /= np.linalg.norm(root_axis)
            branches = []
            for end in corners:
                d = end - tip
                size = np.linalg.norm(d)
                if not 0.65 < size * g < 22 or np.linalg.norm(end - start) * g < 0.55:
                    continue
                u = d / size
                if u @ root_axis > 0.73 or not shape.covers(LineString((end, tip))):
                    continue
                strength = arm_support(tip, end, proof, g)
                side = root_axis[0] * u[1] - root_axis[1] * u[0]
                branches.append((end, u, side, strength))
            best = []
            for a, ua, side_a, str_a in branches:
                for b, ub, side_b, str_b in branches:
                    if side_a <= 0 or side_b >= 0 or ua @ ub > 0.46:
                        continue
                    # Each of the three sectors must form a plausible continuous face.
                    if (ua[0] * ub[1] - ua[1] * ub[0]) < -0.035:
                        continue
                    evidence = max(str_a, str_b) + 0.65 * min(str_a, str_b)
                    if evidence < 0.10:
                        continue
                    rank = evidence - 0.008 * g * (
                        np.linalg.norm(a - tip) + np.linalg.norm(b - tip)
                    )
                    best.append((rank, a, b, str_a, str_b))
            for _, a, b, sa, sb in sorted(best, key=lambda x: -x[0])[:1]:
                yield np.stack((start, tip)), np.stack((a, b)), [min(sa, sb), ds, 0.0, max(sa, sb)]
