"""Refine shared fold endpoints together using sustained optical profiles on the original roof."""

from __future__ import annotations

import math

import cv2
import numpy as np
from shapely.geometry import LineString, Point, box

from ...roof_topology import lab_lightness

VERSION = "connected-optical-fold-fit-v3"
MAX_SHIFT_M = 0.80


def _shift(light, mask, a, b, gsd):
    delta = b - a
    length = np.linalg.norm(delta)
    if length * gsd < 2:
        return None
    normal = np.array([-delta[1], delta[0]]) / length
    along = np.linspace(0.14, 0.86, max(12, min(140, round(length * gsd / 0.22))))
    offsets = np.linspace(-MAX_SHIFT_M, MAX_SHIFT_M, 21)
    bands = np.array([-0.46, -0.21, 0, 0.21, 0.46])
    pixels = (
        a
        + along[:, None, None, None] * delta
        + (offsets[None, :, None, None] + bands[None, None, :, None]) * normal / gsd
    )
    x, y = pixels.transpose(3, 0, 1, 2).astype(np.float32)
    shape = x.shape
    gx, gy = x.reshape(len(along), -1), y.reshape(len(along), -1)
    inside = cv2.remap(mask, gx, gy, cv2.INTER_NEAREST).reshape(shape).all(axis=(1, 2))
    if inside.sum() < max(8, len(along) * 0.5):
        return None
    samples = cv2.remap(light, gx, gy, cv2.INTER_LINEAR).reshape(shape)[inside]
    # Compare the same roof pixels at all offsets. A single bright tile or shaded patch
    # cannot select a displaced line unless the response persists along several spans.
    step = samples[:, :, 0] - samples[:, :, -1]
    stripe = samples[:, :, 2] - (samples[:, :, 1] + samples[:, :, 3]) / 2

    def sustained(arr):
        parts = np.array([np.median(group, axis=0) for group in np.array_split(arr, 3)])
        signed = parts * np.sign(np.median(parts, axis=0))
        return np.maximum(0, np.quantile(signed, 0.25, axis=0))

    scores = sustained(step) + 0.8 * sustained(stripe) - 1.4 * abs(offsets)
    best = int(np.argmax(scores))
    gain = scores[best] - scores[len(offsets) // 2]
    if gain < 1.5 or scores[best] < 5 or abs(offsets[best]) < 0.12:
        return None
    return normal, float(offsets[best]), float(min(5, gain))


def fit(photo, roof, lines, gsd):
    """Propose a connected 2D line drawing. Every original line, type and shared vertex is retained."""
    if (
        not np.isfinite(gsd)
        or gsd <= 0
        or roof.is_empty
        or not roof.is_valid
        or not box(0, 0, *photo.size).buffer(0.001).covers(roof)
    ):
        raise ValueError("A valid eave, source frame and positive ground scale are required")
    xmin, ymin, xmax, ymax = roof.bounds
    pad = max(4, math.ceil(1.4 / gsd))
    left, top = max(0, math.floor(xmin) - pad), max(0, math.floor(ymin) - pad)
    sub = photo.crop(
        (
            left,
            top,
            min(photo.width, math.ceil(xmax) + pad),
            min(photo.height, math.ceil(ymax) + pad),
        )
    )
    light = cv2.GaussianBlur(lab_lightness(sub), (0, 0), max(0.65, 0.11 / gsd))
    mask = np.zeros(light.shape, np.uint8)
    origin = np.array([left, top])
    for ring, fill in [(roof.exterior, 1), *((h, 0) for h in roof.interiors)]:
        cv2.fillPoly(mask, [np.rint(np.asarray(ring.coords) - origin).astype(np.int32)], fill)
    positions, constraints, fixed, signals = {}, {}, set(), []
    edges = []
    for i, row in enumerate(lines):
        points = np.asarray(row["points"], dtype=float)
        keys = [tuple(np.round(p, 6)) for p in points]
        for k, p in zip(keys, points, strict=True):
            positions.setdefault(k, p)
            constraints.setdefault(k, [])
        if row["kind"] not in ("ridge", "valley") or len(points) != 2:
            fixed.update(keys)
            continue
        a, b = points
        length = np.linalg.norm(b - a)
        if length * gsd < 0.8:
            fixed.update(keys)
            continue
        observed = _shift(light, mask, a - origin, b - origin, gsd)
        if observed is None:
            normal = np.array([-(b - a)[1], (b - a)[0]]) / length
            distance, weight = 0, 0.65
        else:
            normal, distance, weight = observed
            signals.append(
                {"id": row.get("id", f"fold-{i + 1}"), "normalShiftM": round(distance, 3)}
            )
        for k in keys:
            constraints[k].append((normal, distance, weight))
        edges.append(keys)
    # Move a branch and its immediate arms only when two independent directions
    # locate the branch. An isolated texture line cannot move a whole valley.
    hubs = set()
    for key, local in constraints.items():
        if key in fixed or len(local) < 3:
            continue
        measured = [n for n, d, _ in local if d != 0]
        if any(abs(a @ b) < 0.90 for i, a in enumerate(measured) for b in measured[:i]):
            hubs.add(key)
    supported = {k for edge in edges if any(k in hubs for k in edge) for k in edge}
    moved = {}
    for k, point in positions.items():
        local = constraints[k]
        if k in fixed or k not in supported or (len(local) >= 3 and k not in hubs):
            moved[k] = point
            continue
        rows = [(np.array([1.0, 0.0]), 0.0, 0.3), (np.array([0.0, 1.0]), 0.0, 0.3), *constraints[k]]
        weights = np.sqrt([w for _, _, w in rows])
        matrix = np.array([n for n, _, _ in rows]) * weights[:, None]
        target = np.array([d for _, d, _ in rows]) * weights
        shift = np.linalg.lstsq(matrix, target, rcond=None)[0]
        shift *= min(1.0, MAX_SHIFT_M / max(1e-10, np.linalg.norm(shift)))
        trial = point + shift / gsd
        if np.linalg.norm(shift) > 0.01 and roof.boundary.distance(Point(point)) * gsd < 0.2:
            ring = min((roof.exterior, *roof.interiors), key=Point(point).distance)
            trial = np.asarray(ring.interpolate(ring.project(Point(trial))).coords[0])
        moved[k] = trial if np.linalg.norm(trial - point) * gsd <= MAX_SHIFT_M + 1e-7 else point
    fitted = [
        {**r, "points": [moved[tuple(np.round(p, 6))].tolist() for p in r["points"]]} for r in lines
    ]
    prior = [LineString(r["points"]) for r in lines]
    after = [LineString(r["points"]) for r in fitted]
    invalid = any(
        f.length < 0.8 * g.length
        or f.difference(roof).length * gsd > g.difference(roof).length * gsd + 0.08
        for f, g in zip(after, prior, strict=True)
    ) or any(
        (a.crosses(b) and not prior[i].crosses(prior[j]))
        or (prior[i].distance(prior[j]) <= 1e-6 and a.distance(b) > 1e-6)
        for i, a in enumerate(after)
        for j, b in enumerate(after[:i])
    )
    max_move = max(
        (np.linalg.norm(pt - positions[k]) * gsd for k, pt in moved.items()), default=0.0
    )
    if invalid:
        fitted = [{**r, "points": np.asarray(r["points"]).tolist()} for r in lines]
    return {
        "version": VERSION,
        "lines": fitted,
        "profileSignals": signals,
        "supportedBranchPoints": [positions[k].tolist() for k in sorted(hubs)],
        "status": "topology_guard"
        if invalid
        else ("optical_fit" if max_move > 0.01 else "original"),
        "maximumMoveM": 0.0 if invalid else round(float(max_move), 4),
    }
