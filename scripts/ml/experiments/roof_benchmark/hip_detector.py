"""Suggest missing hips for review from convex eaves, roof crests and original RGB."""

from __future__ import annotations

import math

import cv2
import numpy as np
from py_straight_skeleton import compute_skeleton
from shapely.affinity import scale, translate
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.polygon import orient

from ...roof_line_fit import image_segments
from ...roof_structure import regularize_eave_corners
from ...roof_topology import SUPPORT_RULES, _line_supported_length, lab_lightness

VERSION = "convex-eave-hip-review-v1"
MIN_RUN_M = 1.4


def _corner_arcs(eave, gsd):
    """Get inward branches of the straight skeleton that actually start at convex eaves."""
    metric = scale(eave, gsd, gsd, origin=(0, 0))
    # A nearly collinear pair on a segmented fascia otherwise yields a spurious diagonal.
    simple = metric.simplify(0.55, preserve_topology=True)
    if not simple.is_valid or simple.area < 0.9 * metric.area or simple.area > 1.1 * metric.area:
        return []
    poly = orient(regularize_eave_corners(simple)["polygon"], sign=1)
    if len(poly.exterior.coords) > 150:
        return []
    ring = np.asarray(poly.exterior.coords[:-1])
    skeleton = compute_skeleton(
        list(map(tuple, ring)), [list(h.coords[:-1]) for h in poly.interiors]
    )
    arcs = []
    for start, end in skeleton.arc_iterator():
        if start.time > end.time:
            start, end = end, start
        if start.time > 1e-7 or end.time <= 0:
            continue
        a = np.array([start.position.x, start.position.y])
        b = np.array([end.position.x, end.position.y])
        i = int(np.argmin(np.linalg.norm(ring - a, axis=1)))
        if np.linalg.norm(ring[i] - a) > 1e-6:
            continue
        prev, nxt = ring[i - 1] - a, ring[(i + 1) % len(ring)] - a
        lengths = np.linalg.norm(prev) * np.linalg.norm(nxt)
        if lengths == 0:
            continue
        sin_turn = (nxt[0] * prev[1] - nxt[1] * prev[0]) / lengths
        if sin_turn < 0.62 or min(np.linalg.norm(prev), np.linalg.norm(nxt)) < 0.9:
            continue
        if np.linalg.norm(b - a) < MIN_RUN_M or metric.boundary.distance(Point(a)) > 0.65:
            continue
        arcs.append((a / gsd, b / gsd))
    return arcs


def _band_signal(light, mask, a, b, gsd):
    """Measure a sustained face brightness change or cap-tile stripe on both sides of the line."""
    vector = b - a
    length = float(np.linalg.norm(vector))
    normal = np.array([-vector[1], vector[0]]) / length
    along = np.linspace(0.12, 0.91, max(9, int(length * 0.65)))
    points = a + along[:, None] * vector
    # All samples in a station must land on the roof. Ground, fascia and gutter cannot qualify.
    offsets = np.array([-0.65, -0.38, -0.14, 0, 0.14, 0.38, 0.65]) / gsd
    grid = points[:, None, :] + offsets[None, :, None] * normal
    xs, ys = (np.rint(grid[:, :, i]).astype(int) for i in (0, 1))
    h, w = light.shape
    inside = ((xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)).all(axis=1)
    xs, ys = xs[inside], ys[inside]
    valid = mask[ys, xs].all(axis=1)
    if valid.sum() < max(7, len(points) * 0.60):
        return 0.0, 0.0
    values = light[ys[valid], xs[valid]]
    flanks = (values[:, 0] + values[:, 1]) / 2, (values[:, -2] + values[:, -1]) / 2
    step = flanks[0] - flanks[1]
    stripe = values[:, 3] - (values[:, 2] + values[:, 4]) / 2

    # The lower quartile of the signed, spatially aggregated response discourages single bright tiles.
    def sustained(signal):
        chunks = [part.mean() for part in np.array_split(signal, 4)]
        sign = 1 if np.median(chunks) >= 0 else -1
        return float(max(0.0, np.quantile(np.array(chunks) * sign, 0.25)))

    return sustained(step), sustained(stripe)


def _candidate_paths(a, apex, observations, ridges, gsd):
    """Try the geometric end and nearby optically observed trajectories from the same corner."""
    yield a, apex, "corner bisector"
    axis = apex - a
    length = np.linalg.norm(axis)
    unit = axis / length
    normal = np.array([-unit[1], unit[0]])
    # The outline is a segmented eave, while a tiled hip cap has a finite width. A
    # pixel-scale offset can place the sample on the cap instead of the adjoining tiles.
    for shift in (-0.30, 0.30):
        yield a + normal * shift / gsd, apex + normal * shift / gsd, "parallel corner profile"
    # Unequal pitches move the hip's top along the ridge. Derive alternate endpoints
    # from the available crest and allow only a local angular change at the eave corner.
    point = Point(apex)
    crest = min(ridges, key=point.distance)
    if point.distance(crest) <= min(1.2 / gsd, length * 0.36):
        station = crest.project(point)
        for delta in (-0.25, 0.0, 0.25):
            pos = float(np.clip(station + length * delta, 0, crest.length))
            end = np.array(crest.interpolate(pos).coords[0])
            vec = end - a
            run = np.linalg.norm(vec)
            if run >= 0.60 * length and (vec / run) @ unit >= math.cos(math.radians(21)):
                yield a, end, "corner to fitted crest"
    # The end of a hip can meet the ridge off the equal-pitch skeleton.
    # Fit it to a sustained image line and stop at a nearby ridge or the expected corner-run length.
    for edge in observations:
        xy = np.asarray(edge["points"]) / gsd
        v = xy[1] - xy[0]
        v /= np.linalg.norm(v)
        if v @ unit < 0:
            v = -v
        if v @ unit < math.cos(math.radians(23)):
            continue
        normal = np.array([-v[1], v[0]])
        distance = float((xy[0] - a) @ normal)
        along = np.sort((xy - a) @ v)
        if abs(distance) * gsd > 0.50 or along[0] > length * 0.65 or along[1] < length * 0.35:
            continue
        start = a + normal * distance
        ray = LineString([start + v * length * 0.5, start + v * length * 1.5])
        hits = [
            hit
            for crest in ridges
            if (hit := ray.intersection(crest)).geom_type == "Point" and not hit.is_empty
        ]
        end = (
            np.asarray(min(hits, key=lambda x: x.distance(Point(apex))).coords[0])
            if hits
            else start + v * length
        )
        yield start, end, "corner and original-image segment"


def propose(image, eave: Polygon, lines, gsd):
    """Return review candidates alongside the existing graph. Distances are metres on an isotropic pixel grid."""
    empty = {"version": VERSION, "candidates": [], "eligibleCorners": 0}
    if not np.isfinite(gsd) or gsd <= 0 or not eave.is_valid or eave.is_empty or eave.area <= 0:
        raise ValueError("Valid roof polygon and positive image ground scale required")
    if not box(0, 0, *image.size).buffer(0.001).covers(eave):
        raise ValueError("Roof polygon is outside this image")
    if any(line["kind"] == "hip" for line in lines):
        return {**empty, "status": "existing_hips"}
    crests = [line["points"] for line in lines if line["kind"] == "ridge"]
    if not crests:
        return {**empty, "status": "no_pitched_crest"}
    # Normalise the processing window so running on a wider scene does not change
    # the local contrast enhancement, line detector grid, or memory requirement.
    x0, y0, x1, y1 = eave.bounds
    pad = max(8, math.ceil(1.6 / gsd))
    x0, y0 = max(0, math.floor(x0) - pad), max(0, math.floor(y0) - pad)
    x1, y1 = min(image.width, math.ceil(x1) + pad), min(image.height, math.ceil(y1) + pad)
    origin = np.array([x0, y0])
    image = image.crop((x0, y0, x1, y1))
    eave = translate(eave, -x0, -y0)
    ridges = [LineString(np.asarray(points) - origin) for points in crests]
    try:
        arcs = _corner_arcs(eave, gsd)
    except (RuntimeError, ArithmeticError, ValueError):
        return {**empty, "status": "unsupported_eave"}
    if not arcs:
        return {**empty, "status": "no_eligible_corner"}
    h, w = image.height, image.width
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.rint(eave.exterior.coords).astype(np.int32)], 1)
    for hole in eave.interiors:
        cv2.fillPoly(mask, [np.rint(hole.coords).astype(np.int32)], 0)
    metric = scale(eave, gsd, gsd, origin=(0, 0))
    observations = image_segments(image, metric, [[1 / gsd, 0], [0, 1 / gsd], [0, 0]])
    light = cv2.GaussianBlur(lab_lightness(image), (0, 0), max(0.65, 0.12 / gsd))
    found = []
    for a, apex in arcs:
        proposals = []
        for start, end, construction in _candidate_paths(a, apex, observations, ridges, gsd):
            seg = LineString([start, end])
            if seg.intersection(eave).length < 0.9 * seg.length:
                continue
            share = _line_supported_length(
                [start * gsd, end * gsd], observations, SUPPORT_RULES
            ) / (seg.length * gsd)
            step, stripe = _band_signal(light, mask, start, end, gsd)
            optical = share >= 0.44 and (step >= 2.0 or stripe >= 1.0)
            unit = (end - start) / seg.length
            offset = np.array([-unit[1], unit[0]]) * 0.65 / gsd
            controls = [
                _band_signal(light, mask, start + delta, end + delta, gsd)
                for delta in (offset, -offset)
            ]
            flank_step, flank_stripe = np.mean(controls, axis=0)
            contrast = (
                step >= SUPPORT_RULES["crease_threshold_l"] and step >= flank_step + 2.0
            ) or (stripe >= 2.3 and stripe >= flank_stripe + 1.4)
            if not (optical or contrast):
                continue
            rank = min(1.0, share) + min(1.0, step / 10) + min(0.7, stripe / 6)
            supported = share >= 0.5 and contrast
            proposals.append(
                (
                    rank,
                    {
                        "kind": "hip",
                        "points": [(start + origin).tolist(), (end + origin).tolist()],
                        "confidence": "visible" if supported else "uncertain",
                        "evidence": {
                            "construction": construction,
                            "interiorLineCoverage": round(share, 3),
                            "faceContrastL": round(step, 2),
                            "capContrastL": round(stripe, 2),
                            "adjacentStepL": round(float(flank_step), 2),
                            "adjacentCapL": round(float(flank_stripe), 2),
                            "scope": "outward-fold hypothesis for image review; slope unmeasured",
                        },
                    },
                )
            )
        if proposals:
            found.append(max(proposals, key=lambda proposal: proposal[0])[1])
    found.sort(key=lambda edge: tuple(edge["points"][0]))
    for i, edge in enumerate(found, 1):
        edge["id"] = f"corner-hip-{i:02d}"
    return {
        "version": VERSION,
        "status": "proposed" if found else "no_image_support",
        "eligibleCorners": len(arcs),
        "candidates": found,
    }
