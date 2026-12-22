"""Distinguish visible hips from short-cap or gable-verge alternatives at pitched roof ends."""

from __future__ import annotations

import math

import cv2
import numpy as np
from shapely.affinity import scale, translate
from shapely.geometry import LineString, Point

from ...roof_line_fit import image_segments
from ...roof_structure import regularize_eave_corners
from ...roof_topology import SUPPORT_RULES, _line_supported_length, lab_lightness
from . import hip_detector

VERSION = "pitched-end-hip-review-v2.1"


def _end_edges(roof, ridges, gsd):
    """Locate a substantial transverse eave at a free ridge terminal, independent of the address."""
    metric = scale(roof, gsd, gsd, origin=(0, 0))
    boundary = regularize_eave_corners(metric.simplify(0.48))["polygon"]
    vertices = np.asarray(boundary.exterior.coords) / gsd
    ends = {}
    for rid, points in enumerate(ridges):
        line = np.asarray(points, dtype=float)
        for end_index in (0, -1):
            end = line[end_index]
            inner = line[1] if end_index == 0 else line[-2]
            if any(
                i != rid and LineString(other).distance(Point(end)) * gsd < 0.35
                for i, other in enumerate(ridges)
            ):
                continue
            length = np.linalg.norm(inner - end)
            if length * gsd < 1.6:
                continue
            axis = (inner - end) / length
            for i, (a, b) in enumerate(zip(vertices, vertices[1:], strict=False)):
                side = b - a
                width = np.linalg.norm(side)
                if not 2.5 <= width * gsd <= 15.0:
                    continue
                tangent = side / width
                lateral = float(axis @ tangent)
                if abs(lateral) > 0.44:
                    continue
                normal = np.array([-tangent[1], tangent[0]])
                delta = float((a - end) @ normal / (axis @ normal))
                cross = end + delta * axis
                along = (cross - a) @ tangent / width
                if not 0.19 <= along <= 0.81 or abs(delta) * gsd > 1.45:
                    continue
                if not roof.contains(Point(cross + axis * min(width * 0.25, 1.0 / gsd))):
                    continue
                if roof.contains(Point(cross - axis * 0.8 / gsd)):
                    continue
                rank = abs(delta) * gsd + abs(lateral) + abs(along - 0.5)
                if i not in ends or rank < ends[i][0]:
                    ends[i] = rank, (a, b, cross, axis, rid, end_index)
    return [entry for _, entry in sorted(ends.values(), key=lambda v: tuple(v[1][2]))]


def _seam(light, mask, a, b, gsd):
    """Use narrow bands on roof pixels so a bright wall or shaded lawn cannot supply a hip."""
    v = b - a
    length = np.linalg.norm(v)
    normal = np.array([-v[1], v[0]]) / length
    stations = np.linspace(0.18, 0.89, max(10, round(length)))
    band = np.array([-0.31, -0.16, 0.0, 0.16, 0.31]) / gsd
    pts = a + stations[:, None, None] * v + band[None, :, None] * normal
    x, y = np.rint(pts).astype(int).transpose(2, 0, 1)
    valid = ((x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])).all(axis=1)
    x, y = x[valid], y[valid]
    good = mask[y, x].all(axis=1)
    if good.sum() < max(5, len(stations) / 2):
        return 0.0, 0.0
    samples = light[y[good], x[good]]
    left = samples[:, :2].mean(axis=1)
    right = samples[:, -2:].mean(axis=1)

    def consistent(signal):
        signed = [float(v.mean()) for v in np.array_split(signal, 3)]
        direction = 1 if np.median(signed) >= 0 else -1
        return float(max(0, min(direction * v for v in signed)))

    return consistent(left - right), consistent(samples[:, 2] - (left + right) / 2)


def _score_leg(a, apex, gsd, light, mask, observed):
    length_m = np.linalg.norm(apex - a) * gsd
    share = _line_supported_length([a * gsd, apex * gsd], observed, SUPPORT_RULES) / length_m
    step, stripe = _seam(light, mask, a, apex, gsd)
    return min(1.0, share) + min(1.0, step / 8) + min(0.75, stripe / 5), {
        "lineShare": round(float(share), 3),
        "faceContrastL": round(step, 2),
        "capContrastL": round(stripe, 2),
    }


def _end_candidates(image, roof, lines, gsd):
    ridges = [line for line in lines if line["kind"] == "ridge"]
    anchors = _end_edges(roof, [r["points"] for r in ridges], gsd)
    if not anchors:
        return []
    xmin, ymin, xmax, ymax = roof.bounds
    pad = max(8, math.ceil(1.6 / gsd))
    left, top = max(0, math.floor(xmin) - pad), max(0, math.floor(ymin) - pad)
    crop = image.crop(
        (
            left,
            top,
            min(image.width, math.ceil(xmax) + pad),
            min(image.height, math.ceil(ymax) + pad),
        )
    )
    offset = np.array([left, top])
    chip_roof = translate(roof, -left, -top)
    mask = np.zeros((crop.height, crop.width), np.uint8)
    cv2.fillPoly(mask, [np.rint(chip_roof.exterior.coords).astype(np.int32)], 1)
    for hole in chip_roof.interiors:
        cv2.fillPoly(mask, [np.rint(hole.coords).astype(np.int32)], 0)
    light = cv2.GaussianBlur(lab_lightness(crop), (0, 0), max(0.6, 0.10 / gsd))
    metric = scale(chip_roof, gsd, gsd, origin=(0, 0))
    observed = image_segments(crop, metric, [[1 / gsd, 0], [0, 1 / gsd], [0, 0]])
    results = []
    for idx, (a, b, cross, axis, rid, end_index) in enumerate(anchors, 1):
        width = float(np.linalg.norm(b - a))
        tests = []
        for ratio in (0.10, 0.16, 0.22, 0.28, 0.34, 0.40):
            apex = cross + ratio * width * axis
            if not roof.contains(Point(apex)):
                continue
            if any(
                LineString([v, apex]).intersection(roof).length < 0.88 * np.linalg.norm(apex - v)
                for v in (a, b)
            ):
                continue
            legs = [
                _score_leg(v - offset, apex - offset, gsd, light, mask, observed) for v in (a, b)
            ]
            grades = [score for score, _ in legs]
            # Favour a common endpoint with evidence on both legs. One high-contrast fascia
            # must not turn the opposite diagonal into a visible hip.
            joint = min(grades) + 0.3 * max(grades)
            tests.append(
                (joint, -abs(ratio - 0.25), ratio, apex, [evidence for _, evidence in legs])
            )
        if not tests:
            continue
        joint, _, ratio, apex, legs = max(tests, key=lambda v: v[:2])
        both_visible = all(
            v["lineShare"] >= 0.5 and (v["faceContrastL"] >= 6 or v["capContrastL"] >= 3)
            for v in legs
        )
        # A plain image supplies no optical evidence for either alternative. It can still
        # appear in the end inventory, with no advertised geometry.
        has_cue = any(
            v["lineShare"] >= 0.30 or v["faceContrastL"] >= 3 or v["capContrastL"] >= 2
            for v in legs
        )
        tier = (
            "image_supported"
            if both_visible
            else ("end_needs_review" if has_cue else "no_interior_cue")
        )
        result = {
            "endId": f"end-{idx:02d}",
            "ridgeId": ridges[rid].get("id", f"ridge-{rid + 1}"),
            "ridgeEndpoint": 0 if end_index == 0 else 1,
            "endEave": [a.tolist(), b.tolist()],
            "endWidthM": round(width * gsd, 3),
            "crestSetbackM": round(ratio * width * gsd, 3),
            "jointEvidence": round(float(joint), 3),
            "tier": tier,
            "lines": [],
        }
        if has_cue:
            for tag, v, evidence in zip(("a", "b"), (a, b), legs, strict=True):
                result["lines"].append(
                    {
                        "id": f"cap-{idx:02d}-{tag}",
                        "kind": "hip",
                        "points": [v.tolist(), apex.tolist()],
                        "confidence": "visible" if both_visible else "uncertain",
                        "evidence": {
                            "construction": "paired short-cap hypothesis at pitched roof end",
                            "opposingInterpretation": "pitched gable verge or fascia",
                            "endId": result["endId"],
                            "ridgeId": result["ridgeId"],
                            **evidence,
                        },
                    }
                )
        results.append(result)
    return results


def propose(image, eave, lines, gsd):
    """Offer high-evidence creases and keep competing, unresolved pitched-end interpretations separate."""
    previous = hip_detector.propose(image, eave, lines, gsd)
    result = {
        "version": VERSION,
        "status": previous["status"],
        "eligibleCorners": previous["eligibleCorners"],
        "candidates": [],
        "reviewAlternatives": [],
        "ends": [],
        "withheldCorners": [],
    }
    if previous["status"] in ("existing_hips", "no_pitched_crest", "unsupported_eave"):
        return result
    crests = [LineString(f["points"]) for f in lines if f["kind"] == "ridge"]
    for edge in previous["candidates"]:
        seg = LineString(edge["points"])
        end = Point(edge["points"][-1])
        # Stop a proposed hip at its own crest; crossing an intervening through-ridge
        # would otherwise create a physically inconsistent fold at the same level.
        crosses = any(
            seg.crosses(crest) and seg.intersection(crest).distance(end) * gsd > 0.35
            for crest in crests
        )
        if crosses or edge["confidence"] != "visible":
            result["withheldCorners"].append(
                {"id": edge["id"], "reason": "crosses crest" if crosses else "single optical cue"}
            )
        else:
            result["candidates"].append(edge)
    for group in _end_candidates(image, eave, lines, gsd):
        result["ends"].append(group)
        anchors = group["endEave"]
        same_end = [
            edge
            for edge in result["candidates"]
            if min(math.dist(edge["points"][0], vertex) for vertex in anchors) * gsd <= 0.65
        ]
        if group["tier"] == "image_supported":
            for edge in same_end:
                result["candidates"].remove(edge)
            result["candidates"].extend(group["lines"])
        if group["tier"] == "end_needs_review":
            # Keep the two interpretations in the end inventory, but never count
            # two different guesses from the same corner as separate output hips.
            result["reviewAlternatives"].extend(
                leg
                for leg in group["lines"]
                if all(
                    math.dist(leg["points"][0], edge["points"][0]) * gsd > 0.65 for edge in same_end
                )
            )
    result["status"] = (
        "image_supported"
        if result["candidates"]
        else ("ends_need_review" if result["reviewAlternatives"] else "no_image_support")
    )
    return result
