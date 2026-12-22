"""Partial lower covers anchored to an existing eave. Source pixels, lengths in m."""

import cv2
import numpy as np
from shapely.geometry import Polygon

from .roof_footprint_parts import parallel_runs
from .roof_level_support import mag, sample, segments
from .roof_missing_wings import unit


def scan(rgb, g, a, b, lines):
    """Look along and across the join. Another unit can continue the same
    eave, so clip its length to the anchor instead of following it next door."""
    u = unit(b - a)
    v = u[::-1] * [1, -1]
    width = float(mag(b - a) * g)
    if not 2.2 <= width <= 48:
        return
    # An extra strip outside each far edge is needed to assess ground cover.
    n = int(np.ceil(width / 0.16))
    d = np.arange(0.0, 12.1, 0.16)
    axis = np.linspace(0.0, width, n + 1)
    grid = a + (axis[:, None] * u + d[:, None, None] * v) / g
    inside = (np.minimum(grid, np.array(rgb.shape[:2][::-1]) - 1 - grid) * g >= 1.45).all(2)
    if not inside[7:].any():
        return

    def delta(norm):
        z = cv2.remap(
            rgb,
            np.asarray(grid + 0.24 * norm / g, "f4"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        f = cv2.remap(
            rgb,
            np.asarray(grid - 0.24 * norm / g, "f4"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return np.minimum(1.0, mag(z.astype("f4") - f) / 85)

    rim = delta(v)
    side = delta(u).cumsum(0) / np.arange(1, len(d) + 1)[:, None]
    rails = parallel_runs(lines, a, u, v, g)
    rails = rails[
        (rails[:, 1] > 1) & (rails[:, 0] < width - 1) & (rails[:, 2] > 0.9) & (rails[:, 2] < 12)
    ]
    signal = rim * 0.78
    for lo, hi, h in rails:
        if hi - lo < 1.45:
            continue
        y = round(h / 0.16)
        x = (axis >= lo - 0.12) & (axis <= hi + 0.12)
        signal[y, x] += 0.26
    # The ends of the existing edge always compete with measured partial runs.
    peaks = cv2.dilate(side, np.ones((1, 7), np.uint8))
    top = np.argsort(-np.where(side == peaks, side, 0.0), axis=1)[:, :4]
    ends = np.broadcast_to([0, n], (len(d), 2))
    xs = np.column_stack([ends, top])
    first, last = np.triu_indices(xs.shape[1], 1)
    left = np.minimum(xs[:, first], xs[:, last])
    right = np.maximum(xs[:, first], xs[:, last])
    yy = np.arange(len(d))[:, None]
    length = axis[right] - axis[left]
    valid = (
        (length >= 2.1)
        & (d[:, None] >= 1.1)
        & (length * d[:, None] >= 9.0)
        & (length * d[:, None] <= 210.0)
    )
    valid &= inside[yy, left] & inside[yy, right]
    if not valid.any():
        return
    cum = np.cumsum(signal, axis=1)
    across = (cum[yy, right] - cum[yy, left]) / np.maximum(right - left, 1)
    s1 = side[yy, left]
    s2 = side[yy, right]
    full = (left == 0) & (right == n)
    quality = (
        across + 0.38 * np.minimum(s1, s2) + 0.14 * np.maximum(s1, s2) + 0.085 * length / width
    )
    valid &= (across > 0.16) & (full | ((s1 > 0.19) | (left == 0)) & ((s2 > 0.19) | (right == n)))
    kept = []
    for all_width, limit in [(True, 3), (False, 4)]:
        ok = valid & (full == all_width)
        if not ok.any():
            continue
        ids = np.flatnonzero(ok)
        order = ids[np.argsort(-quality.ravel()[ids], kind="stable")[:60]]
        count = 0
        for idx in order:
            j, k = divmod(int(idx), left.shape[1])
            lo, hi = axis[left[j, k]], axis[right[j, k]]
            lo = 0 if lo < 0.45 else lo
            hi = width if hi > width - 0.45 else hi
            near = rails[
                (abs(rails[:, 2] - d[j]) < 0.21) & (rails[:, 1] > lo + 1) & (rails[:, 0] < hi - 1)
            ]
            depth = d[j]
            if len(near):
                cover = np.minimum(hi, near[:, 1]) - np.maximum(lo, near[:, 0])
                depth = near[np.argmax(cover), 2]
            if any(abs(x - lo) + abs(y - hi) + 1.7 * abs(h - depth) < 1.25 for x, y, h in kept):
                continue
            start = a if not lo else a + u * lo / g
            end = b if hi == width else a + u * hi / g
            rect = np.array([start, start + v * depth / g, end + v * depth / g, end])
            if (np.minimum(rect, np.array(rgb.shape[:2][::-1]) - 1 - rect) * g < 1.44).any():
                continue
            dims = np.array(
                [
                    width,
                    hi - lo,
                    depth,
                    (hi - lo) / width,
                    quality[j, k],
                    across[j, k],
                    min(s1[j, k], s2[j, k]),
                    max(s1[j, k], s2[j, k]),
                    float(lo == 0) + float(hi == width),
                ]
            )
            kept.append((lo, hi, depth))
            yield rect, dims
            count += 1
            if count == limit:
                break


def bands(rgb, g, q):
    """Measure both returns, the seam and the ground beyond the far eave."""
    delta = np.roll(q, -1, axis=1) - q
    normal = unit(delta)[:, :, [1, 0]] * [-1, 1]
    normal *= np.sign((normal * (q.mean(1, keepdims=True) - q)).sum(2, keepdims=True))
    xy = q[:, :, None] + delta[:, :, None] * np.linspace(0.065, 0.935, 19)[None, None, :, None]
    offsets = np.array([-1.4, -0.92, -0.52, -0.28, -0.12, 0, 0.12, 0.28, 0.52, 0.92, 1.4])
    data = sample(rgb, xy[:, :, :, None] + normal[:, :, None, None, :] * (offsets / g)[:, None])
    light = data.mean(-1)
    green = data[:, :, :, :, 1] - light
    jump = mag(data[:, :, :, 2:] - data[:, :, :, :-2])
    features = []
    for f in (light, green, jump):
        features.extend(
            [f.mean((2, 3)), f.std((2, 3)), f.std(2).mean(-1), f.mean(2).min(2), f.mean(2).max(2)]
        )
    for a, b in ((2, 8), (4, 6), (0, 10)):
        x = data[:, :, :, a] - data[:, :, :, b]
        features.extend([mag(x.mean(2)), mag(x).mean(2), mag(x).std(2)])
    for z in [data[:, :, :, :4], data[:, :, :, -4:]]:
        lum = z.mean(-1)
        features.extend(
            [
                (lum < 0.22).mean((2, 3)),
                (z[:, :, :, :, 1] - lum > 0.04).mean((2, 3)),
                lum.mean((2, 3)),
                lum.std((2, 3)),
            ]
        )
    d = np.stack(features, -1)
    # Reflection-invariant: distinguish the weaker and the stronger return.
    return np.column_stack(
        [d[:, 1], d[:, 3], np.minimum(d[:, 0], d[:, 2]), np.maximum(d[:, 0], d[:, 2])]
    )


def offers(p, rgb, g, lines=None):
    if (
        not np.isfinite(g)
        or g <= 0
        or p.geom_type != "Polygon"
        or p.interiors
        or p.is_empty
        or not p.is_valid
        or len(p.exterior.coords) > 64
    ):
        return []
    if lines is None:
        lines = segments(rgb, g)
    pts = np.asarray(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        pts = pts[::-1]
    result = []
    for i, a in enumerate(pts):
        b = pts[(i + 1) % len(pts)]
        for patch, desc in scan(rgb, g, a, b, lines):
            area = desc[1] * desc[2]
            if area > p.area * g * g * 1.25 or Polygon(patch).intersection(p).area > 1e-5:
                continue
            result.append((i, patch, desc))
    return result


def support(lines, q, g):
    """Count actual line coverage, including continuation beyond each corner."""
    d = np.roll(q, -1, axis=1) - q
    u = unit(d)
    v = u[:, :, [1, 0]] * [-1, 1]
    length = mag(d)[:, :, None] * g
    delta = (lines[None, None] - q[:, :, None, None]) * g
    across = np.abs((delta * v[:, :, None, None]).sum(-1)).max(-1)
    a, b = np.sort((delta * u[:, :, None, None]).sum(-1), axis=-1).transpose(3, 0, 1, 2)
    cover = np.maximum(0, np.minimum(length, b) - np.maximum(a, 0))
    near = across < 0.38
    direct = np.where(near, cover / length, 0)
    past = np.where(near & (cover > 0.5), np.maximum(-a, 0) + np.maximum(b - length, 0), 0)
    strength = np.stack(
        [
            direct.max(-1, initial=0),
            past.max(-1, initial=0),
            direct.sum(-1).clip(0, 1),
            np.where(across < 0.8, cover / length, 0).max(-1, initial=0),
        ],
        -1,
    )
    return np.column_stack(
        [
            strength[:, 1],
            strength[:, 3],
            np.minimum(strength[:, 0], strength[:, 2]),
            np.maximum(strength[:, 0], strength[:, 2]),
        ]
    )


def features(rgb, g, choices, lines):
    from .training.section_evidence import profiles

    rects = np.array([q for _, q, _ in choices])
    return np.column_stack(
        [
            np.array([d for _, _, d in choices]),
            support(lines, rects, g),
            bands(rgb, g, rects),
            profiles(rgb, g, rects),
        ]
    ).astype("f4")
