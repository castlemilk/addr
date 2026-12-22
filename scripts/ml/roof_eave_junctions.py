"""Locate small stepped roof sections where two continuing eaves also fit the original photo.

The result identifies where to inspect. A real attached roof can have a visible join too.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from shapely.geometry import Polygon


def _cross(u, v):
    return u[0] * v[1] - u[1] * v[0]


def _arm_contrast(image, start, end):
    """Consistent signed brightness change along a possible continuation, in native pixels."""
    delta = end - start
    length = np.linalg.norm(delta)
    tangent = delta / length
    normal = np.array([-tangent[1], tangent[0]])
    along = np.linspace(.15, .85, max(5, min(48, math.ceil(length))))
    line = start + along[:, None] * delta
    # Look within a small blur band. All samples on an arm must use the same offset.
    offsets = np.arange(-2., 2.1, .5)
    bands = line[None, :, None, :] + (offsets[:, None] + np.array([-1.5, 1.5]))[:, None, :, None] * normal
    # Vertices are continuous image coordinates. The centre of pixel [0,0] is (.5,.5).
    coords = bands - .5
    low = np.floor(coords.min(axis=(0, 1, 2))).astype(int)
    high = np.ceil(coords.max(axis=(0, 1, 2))).astype(int) + 1
    if np.any(low < 0) or np.any(high > image.size):
        return 0.
    crop = np.array(image.crop((*low, *high)).convert('L'), dtype=np.float32)
    grid = (coords - low).astype(np.float32).reshape(len(offsets), -1, 2)
    values = cv2.remap(crop, grid, None, cv2.INTER_LINEAR).reshape(len(offsets), len(along), 2)
    jumps = values[:, :, 1] - values[:, :, 0]
    # Reversing the ring flips the sign. At least three quarters of an arm must
    # support one contrast direction, so a tile pattern or isolated speck has little weight.
    contrast = np.quantile(jumps * np.sign(np.median(jumps, axis=1))[:, None], .25, axis=1)
    return float(contrast.max())


def eave_junctions(image, outline):
    """Return review locations for outward steps bracketed by two similarly directed eaves."""
    roof = Polygon(outline['ring'], outline.get('holes', []))
    if roof.is_empty or not roof.is_valid or len(roof.exterior.coords) < 7:
        return []
    points = np.asarray(roof.exterior.coords[:-1], dtype=float)
    winding = 1 if roof.exterior.is_ccw else -1
    leads = []
    for i in range(len(points)):
        a, b, c, d, e = points[(np.arange(5) + i) % len(points)]
        segments = np.diff([a, b, c, d, e], axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        if min(lengths) < 3:
            continue
        u, v, w, z = segments / lengths[:, None]
        # Both ends of an outward step are re-entrant. Restrict the extrapolation
        # to two near-parallel pairs with a well-conditioned intersection.
        if min(u @ w, v @ z) < math.cos(math.radians(30)) or winding * _cross(v, w) <= .5:
            continue
        det = _cross(u, z)
        if winding * det >= -.5:
            continue
        reach = _cross(d - b, z) / det
        back = _cross(u, d - b) / det
        if not (3 <= reach <= 2 * lengths[2] and 3 <= back <= 2 * lengths[1]):
            continue
        junction = b + reach * u
        patch = Polygon([b, c, d, junction])
        if not patch.is_valid or not 0 < patch.area <= .15 * roof.area or patch.difference(roof).area > 1e-6:
            continue
        contrast = [_arm_contrast(image, b, junction), _arm_contrast(image, junction, d)]
        if min(contrast) < 18:  # sustained 8-bit luminance contrast on both arms
            continue
        leads.append({'edge_index': (i+2) % len(points), 'junction_pixels': junction.round(2).tolist(),
                      'step_vertices': [(i+k) % len(points) for k in (1, 2, 3)],
                      'contrast_8bit': [round(value, 1) for value in contrast]})
    return sorted(leads, key=lambda lead: -min(lead['contrast_8bit']))
