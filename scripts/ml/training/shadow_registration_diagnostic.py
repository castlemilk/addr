"""Check whether independently located roof landmarks support a larger cross-date translation."""

import cv2
import numpy as np
from PIL import Image

from ..shadow_valleys import luminance, roof_pixels


def edge_channels(rgb, g):
    lum = np.uint8(luminance(rgb))
    norm = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(5, 5)).apply(lum)
    smooth = cv2.GaussianBlur(norm, (0, 0), max(0.65, 0.09 / g))
    x = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    y = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    scale = np.sqrt(cv2.GaussianBlur(x * x + y * y, (0, 0), max(2, 0.60 / g)) + 16**2)
    planes = [x, (x + y) * 0.7071, y, (x - y) * 0.7071]
    channels = np.stack([np.minimum(3, abs(a) / scale) for a in planes], axis=2)
    return cv2.GaussianBlur(channels, (3, 3), 0.65), norm


def controls(gray, roof, mask, g):
    corners = cv2.goodFeaturesToTrack(gray, 90, 0.009, max(3, 0.45 / g), mask=np.uint8(mask))
    raw = [] if corners is None else list(corners.reshape(-1, 2))
    ring = np.asarray(roof.exterior.coords[:-1])
    # Corners of the footprint and distinct image junctions support this roof's shift.
    pool = list(ring) + raw
    points = []
    for p in pool:
        if all(np.linalg.norm(p - q) * g > 1.10 for q in points):
            points.append(p)
    return np.rint(points[:64]).astype(int).reshape(-1, 2)


def correlation(first, second, pt, radius, search):
    x, y = np.rint(pt).astype(int)
    h, w = first.shape[:2]
    if min(x - radius, y - radius, w - 1 - x - radius, h - 1 - y - radius) < 0:
        return None
    lo = np.maximum(0, [x - radius - search, y - radius - search])
    hi = np.minimum([w, h], [x + radius + search + 1, y + radius + search + 1])
    patch = first[y - radius : y + radius + 1, x - radius : x + radius + 1]
    if np.std(patch) < 0.11:
        return None
    match = cv2.matchTemplate(second[lo[1] : hi[1], lo[0] : hi[0]], patch, cv2.TM_CCOEFF_NORMED)
    return match, lo + radius - [x, y]


def register(reference, alternate, roof, g):
    if reference.size != alternate.size or not 0.025 <= g <= 0.45:
        return None, dict(accepted=False, reason="grid")
    rgb = [np.asarray(im.convert("RGB")) for im in (reference, alternate)]
    if np.array_equal(*rgb):
        return None, dict(accepted=False, reason="identical source")
    first, gray = edge_channels(rgb[0], g)
    second, _ = edge_channels(rgb[1], g)
    mask = roof_pixels(gray.shape, roof, np.zeros(2))
    points = controls(gray, roof, mask, g)
    radius = max(6, round(1.06 / g))
    search = max(6, round(4.2 / g))
    shifts = []
    loc = []
    for p in points:
        observed = correlation(first, second, p, radius, search)
        if observed is None:
            continue
        score, offset = observed
        _, best, _, (x, y) = cv2.minMaxLoc(score)
        if best < 0.39:
            continue
        alt = score.copy()
        cv2.circle(alt, (x, y), max(3, round(0.48 / g)), -1, -1)
        if best - float(alt.max()) < 0.028:
            continue
        delta = np.array([x, y]) + offset
        if np.linalg.norm(delta) * g > 4.3:
            continue
        # A match on repeating tile texture must also find its way back.
        back = correlation(second, first, p + delta, radius, search)
        if back is None:
            continue
        reverse, offset2 = back
        _, rev, _, point = cv2.minMaxLoc(reverse)
        if rev < 0.37 or np.linalg.norm(np.array(point) + offset2 + delta) * g > 0.33:
            continue
        shifts.append(delta)
        loc.append(p)
    base = dict(matches=len(loc))
    if len(loc) < 8:
        return None, dict(**base, accepted=False, reason="few roof landmarks")
    pts, delta = np.asarray(loc), np.asarray(shifts)
    # Allocate holdout locations without using their estimated shifts.
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    fit = order[::2]
    check = order[1::2]
    distances = np.linalg.norm(delta[fit, None] - delta[fit][None], axis=2) * g
    cluster = (distances <= 0.46).sum(1)
    vote = delta[fit[np.argmax(cluster)]]
    agreement = np.linalg.norm(delta - vote, axis=1) * g <= 0.46
    training = fit[agreement[fit]]
    if len(training) < 4:
        return None, dict(**base, accepted=False, reason="inconsistent shifts")
    shift = np.median(delta[training], axis=0)
    residual = np.linalg.norm(delta[check] - shift, axis=1) * g
    ok = residual <= 0.42
    verified = check[ok]
    lo = np.asarray(roof.bounds[:2])
    dims = np.asarray(roof.bounds[2:]) - lo
    coverage = (
        np.ptp(pts[verified], axis=0) / np.maximum(1, dims) if len(verified) > 1 else np.zeros(2)
    )
    hull = (
        cv2.contourArea(cv2.convexHull(pts[verified].astype(np.float32)))
        if len(verified) >= 3
        else 0
    )
    diagnostics = dict(
        **base,
        fit=len(training),
        checked=int(ok.sum()),
        heldOut=len(check),
        medianResidualM=round(float(np.median(residual[ok])), 3) if ok.any() else None,
        coverage=float(hull / max(1, roof.area)),
        shiftPixels=shift.tolist(),
    )
    valid = (
        len(verified) >= 4
        and ok.mean() >= 0.55
        and len(training) / len(fit) >= 0.50
        and min(coverage) > 0.30
        and diagnostics["coverage"] > 0.095
        and np.median(residual[ok]) <= 0.24
    )
    if not valid:
        return None, dict(**diagnostics, accepted=False, reason="held-out roof landmarks")
    h, w = gray.shape
    # Require actual pixels around the full roof in the alternate capture.
    if np.any(lo + shift < 1) or np.any(np.asarray(roof.bounds[2:]) + shift > np.array([w, h]) - 2):
        return None, dict(**diagnostics, accepted=False, reason="incomplete roof")
    warp = cv2.warpAffine(
        rgb[1],
        np.float32([[1, 0, -shift[0]], [0, 1, -shift[1]]]),
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return Image.fromarray(warp), dict(**diagnostics, accepted=True)
