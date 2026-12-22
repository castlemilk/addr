"""Fixed-margin view of a candidate, its supporting eave and both returns."""

import cv2
import numpy as np


def window(ring, g):
    a, b, c, d = np.asarray(ring)
    if not np.isfinite(ring).all() or g <= 0 or not np.isfinite(g):
        raise ValueError("Unusable proposal")
    u, v = d - a, b - a
    width, depth = np.linalg.norm(u) * g, np.linalg.norm(v) * g
    if min(width, depth) <= 1e-5:
        raise ValueError("Degenerate proposal")

    def axis(scale, before, after):
        return np.r_[
            np.linspace(-before / scale, 0, 16, endpoint=False),
            np.arange(32) / 32,
            np.linspace(1, 1 + after / scale, 16, endpoint=False),
        ]

    return np.asarray(
        a + u * axis(width, 3.0, 3.0)[None, :, None] + v * axis(depth, 4.0, 3.0)[:, None, None],
        dtype="f4",
    )


def photograph(rgb, grid):
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected RGB image")
    return cv2.remap(rgb, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
