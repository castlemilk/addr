"""Geometry and inference for the from-scratch RGB + footprint valley network."""

from pathlib import Path

import cv2
import numpy as np

SIDE = 96
REGISTRATION = Path(__file__).resolve().parent / "data/fold-model/direct-valleys-v8.json"


def roof_chip(photo, roof, gsd):
    """Return RGB + footprint, top-left source-pixel centre and source pixels per chip pixel."""
    if not roof.is_valid:
        roof = roof.buffer(0)
    if (
        roof.is_empty
        or roof.geom_type not in ("Polygon", "MultiPolygon")
        or not np.isfinite(gsd)
        or gsd <= 0
    ):
        raise ValueError("A valid roof footprint and ground scale are required")
    x0, y0, x1, y1 = roof.bounds
    span = max(x1 - x0, y1 - y0)
    step = (span + 2 * max(1.35 / gsd, 0.06 * span)) / SIDE
    origin = np.array([(x1 + x0) / 2, (y1 + y0) / 2]) - (SIDE - 1) * step / 2
    # Read only a small window from a potentially 4,238-pixel survey tile.
    lo = np.floor(origin - 2).astype(int)
    hi = np.ceil(origin + SIDE * step + 2).astype(int)
    crop = np.asarray(photo.crop((*lo, *hi)).convert("RGB"))
    matrix = np.array([[step, 0, origin[0] - lo[0]], [0, step, origin[1] - lo[1]]])
    rgb = cv2.warpAffine(crop, matrix, (SIDE, SIDE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    mask = np.zeros((SIDE, SIDE), np.uint8)
    for part in [roof] if roof.geom_type == "Polygon" else roof.geoms:
        for idx, ring in enumerate((part.exterior, *part.interiors)):
            coords = np.rint((np.array(ring.coords) - origin) * (16 / step)).astype(np.int32)
            cv2.fillPoly(mask, [coords], 0 if idx else 255, shift=4)
    return np.dstack((rgb, mask)), origin, step


def inputs(chips):
    a = np.moveaxis(np.asarray(chips, dtype=np.float32), -1, 1) / 255
    a[:, :3] = (a[:, :3] - 0.45) / 0.25
    return np.ascontiguousarray(a)
