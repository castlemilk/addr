"""Review image registration separately from roof edits. Never emit replacement rings."""

import cv2
import numpy as np


def features(image):
    # Local normalisation reduces changes of illumination between captures.
    gray = np.log1p(image.astype(np.float32))
    lo = cv2.GaussianBlur(gray, (0, 0), 0.85)
    band = lo - cv2.GaussianBlur(lo, (0, 0), 4)
    texture = cv2.GaussianBlur(band * band, (0, 0), 4)
    normal = band / np.sqrt(texture + 0.004)
    gradient = cv2.magnitude(cv2.Sobel(lo, -1, 1, 0), cv2.Sobel(lo, -1, 0, 1))
    return normal, np.minimum(gradient, 1.5)


def match_block(anchor, search, radius):
    surfaces = [
        cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED) for a, b in zip(anchor, search, strict=True)
    ]
    corr = 0.7 * surfaces[0] + 0.3 * surfaces[1]
    _, best, _, (x, y) = cv2.minMaxLoc(corr)
    if best < 0.31 or x in (0, 2 * radius) or y in (0, 2 * radius):
        return None
    yy, xx = np.indices(corr.shape)
    rivals = corr[(xx - x) ** 2 + (yy - y) ** 2 > 4**2]
    if best - float(rivals.max()) < 0.055:
        return None
    return np.array([x - radius, y - radius], dtype=float)


def compare(original, extended, radius=16):
    """Two grey uint8 captures on the same pixel grid with a known margin.
    A zero pixel in the source warp is treated conservatively as unknown.
    """
    if (
        not isinstance(radius, int)
        or not 6 <= radius <= 128
        or any(
            not isinstance(im, np.ndarray)
            or im.ndim != 2
            or im.dtype != np.uint8
            or min(im.shape) < 64
            for im in (original, extended)
        )
        or extended.shape != tuple(v + 2 * radius for v in original.shape)
    ):
        return dict(shift=None, reason="different grids")
    a, b = features(original), features(extended)
    h, w = original.shape
    votes = []
    for y0, y1 in ((0, h // 2), (h // 2, h)):
        for x0, x1 in ((0, w // 2), (w // 2, w)):
            if np.mean(original[y0:y1, x0:x1] > 0) < 0.9:
                continue
            # Omit an internal border so neighbouring blocks do not vote
            # from a shared strip at their boundary.
            patch = np.s_[y0 + 4 : y1 - 4, x0 + 4 : x1 - 4]
            window = np.s_[y0 + 4 : y1 - 4 + 2 * radius, x0 + 4 : x1 - 4 + 2 * radius]
            move = match_block([v[patch] for v in a], [v[window] for v in b], radius)
            if move is not None:
                votes.append(move)
    if len(votes) < 3:
        return dict(shift=None, reason="insufficient independent regions", votes=len(votes))
    centre = np.median(votes, axis=0)
    spread = float(np.linalg.norm(votes - centre, axis=1).max())
    if spread > 2.5:
        return dict(shift=None, reason="inconsistent regions", votes=len(votes))
    return dict(
        shift=centre.tolist(),
        reason="consistent regions",
        votes=len(votes),
        spread=round(spread, 3),
    )


def review(halves, regions, expected_m, g, tolerance=0.35):
    """Check a proposed image translation. Inputs are independent pixel matches.
    The only output coordinate is a display offset in pixels.
    """

    def hold(reason):
        return dict(state=reason, displayPx=None)

    if not isinstance(g, (int, float)) or not np.isfinite(g) or not 0.025 <= g <= 0.30:
        return hold("unknown scale")

    def vector(value):
        try:
            v = np.asarray(value, dtype=float)
        except (TypeError, ValueError):
            return None
        return v if v.shape == (2,) and np.isfinite(v).all() else None

    move = vector(expected_m)
    if move is None:
        return hold("no translation to check")
    first = vector(halves)
    second = vector(regions.get("shift"))
    if first is None and second is None:
        return hold("inconclusive")
    estimates = [v for v in (first, second) if v is not None]
    if any(np.linalg.norm(v * g - move) > tolerance for v in estimates):
        return hold("conflicting photo evidence")
    if first is None or second is None:
        return hold("one check only")
    if np.linalg.norm(first - second) * g > tolerance:
        return hold("conflicting photo evidence")
    return dict(state="display alignment", displayPx=((first + second) / 2).tolist())
