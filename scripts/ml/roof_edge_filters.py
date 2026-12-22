"""Deskew four cross-sections in metres. Illumination correction never changes the source pixels."""

import cv2
import numpy as np
from shapely import Polygon

from .roof_lower_selection import draw
from .roof_oblique_eaves import samples
from .roof_return_fit import frame
from .roof_wall_sections import clearance

T = np.linspace(0.09, 0.91, 25)
D = np.arange(-16, 17) / 8
OFF = D[8:-8]


def strips(p, rgb, z, g, q):
    """Three free eaves and the actual section of shared wall, in one local frame."""
    origin, u, v, span, (lo, hi, depth) = frame(p, q["edge"], q["part"], g)
    a, b, c, d = np.array(q["part"])
    start = np.array([b, a, d, origin + u * max(lo, 0) / g])
    end = np.array([c, b, c, origin + u * min(hi, span) / g])
    along = start[:, None] + T[None, :, None] * (end - start)[:, None]
    grid = (
        along[:, :, None] + np.stack([v, -u, u, v])[:, None, None, :] * D[None, None, :, None] / g
    )
    return samples(rgb, grid).astype("f4"), samples(z, grid)


def contrast(c):
    # Rectification makes the structuring element perpendicular to the eave.
    # Keep the native luminance for absolute darkness and the log ratio for broad shadows.
    luma = c @ np.array([0.299, 0.587, 0.114], "f4")
    flat = luma.reshape(-1, len(D))
    local = cv2.GaussianBlur(flat, (15, 1), 2.8)
    relative = np.log((flat + 20) / (local + 20))
    k = np.ones((1, 9), np.uint8)
    white = cv2.morphologyEx(relative, cv2.MORPH_TOPHAT, k)
    black = cv2.morphologyEx(relative, cv2.MORPH_BLACKHAT, k)
    colour = (c - luma[..., None]) / (luma[..., None] + 36)
    return luma, colour, white.reshape(luma.shape), black.reshape(luma.shape)


def profile(c, h):
    light, ch, white, black = contrast(c)

    def section(x, k=0):
        return x[:, :, 8 + k : 25 + k]

    def mag(x):
        return np.sqrt(np.sum(x * x, -1))

    bright = section(white)
    shade = section(black)
    field = mag(section(ch, 2) - section(ch, -2))
    raw = abs(section(light, -1) - section(light, 1)) / (
        section(light, -1) + section(light, 1) + 42
    )
    drop = section(h, -2) - section(h, 2)
    # A long high response alone could also be a fence, deep shadow or lane marking.
    # Pass illumination and height evidence separately to the classifier.
    edge = (
        0.45 * np.clip(bright / 0.24, 0, 1)
        + 0.32 * np.clip(field / 0.14, 0, 1)
        + 0.23 * np.clip(raw / 0.15, 0, 1)
    )
    wall = slice(4, 13)
    low = section(light)[3, :, wall].min(1)
    left, right = np.median(light[3, :, :9], 1), np.median(light[3, :, -9:], 1)
    trough = 1 - (low + 12) / (np.minimum(left, right) + 12)
    peak = shade[3, :, wall].max(1)
    gap = (trough > 0.36) & (low < 70) & (peak > 0.28)
    seam = OFF[wall][drop[3, :, wall].argmax(1)]
    step = h[3, :, :6].mean(1) - h[3, :, -6:].mean(1)
    # A rise after the boundary is stronger evidence of two roofs than shadow alone.
    bounce = np.max(h[3, :, 15:] - np.minimum.accumulate(h[3, :, 15:], 1), 1)
    cues = [
        gap.mean(),
        np.median(trough),
        np.median(low),
        np.median(peak),
        np.median(left),
        np.median(right),
        np.median(step),
        np.std(step),
        np.mean(abs(seam)),
        seam.std(),
        np.mean(bounce > 0.48),
        np.median(bounce),
        np.mean(bounce),
        np.max(np.convolve(gap, np.ones(7) / 7, "valid")),
    ]
    for signal in [bright, shade, field, raw, edge, drop]:
        w = signal[:, :, wall]
        loc = w.argmax(2)
        amp = w.max(2)
        for a in [
            np.median(amp, 1),
            amp.std(1),
            loc.std(1),
            np.mean(np.abs(loc - 4) <= 2, 1),
            np.median(np.abs(loc - drop[:, :, wall].argmax(2)), 1),
            w.mean(1).max(1),
        ]:
            cues.extend([a[0], min(a[1:3]), max(a[1:3]), a[3]])
    return np.round(cues, 5).tolist(), edge, drop, bright


def estimate(edge, drop, bright):
    """Fit both ends to one straight rim. Independent laser and photo slopes must agree."""
    step = np.clip(drop / 1.4, 0, 1)
    # A broad derivative across the DSM can have a plateau. Use its centre of mass.
    height = (step**2 @ OFF) / np.maximum((step**2).sum(-1), 0.001)
    signal = edge + 0.30 * step - 0.10 * np.abs(OFF)
    k = signal.argmax(-1)
    vals = np.take_along_axis(edge, k[..., None], 2)[..., 0]
    ridge = np.take_along_axis(bright, k[..., None], 2)[..., 0]
    pos = OFF[k]
    good = (vals > 0.36) & (np.max(drop, 2) > 0.58) & (abs(height - pos) < 0.70)
    # Strong evidence must cover both corners, not only the centre of the facade.
    if min(good[0, :8].sum(), good[0, -8:].sum()) < 5 or good[0].sum() < 18:
        return
    t = T[good[0]]

    def ends(x):
        a = x[0, good[0]]
        # Resistant to trees, cars and other local outliers.
        delta = t[:, None] - t
        i, j = np.where(delta > 0.34)
        slope = np.median((a[i] - a[j]) / delta[i, j])
        return np.median(a - slope * t) + slope * np.array([0.0, 1.0])

    x = ends(pos)
    y = ends(height)
    # Favour a square end unless the measured trend is consistent across the entire span.
    if (
        min(abs(np.diff(x)[0]), abs(np.diff(y)[0])) < 0.44
        or np.max(abs(x - y)) > 0.38
        or np.median(vals[0]) < 0.48
        or (ridge[0] > 0.11).mean() < 0.64
    ):
        return
    front = 0.55 * x + 0.45 * y
    if (
        np.max(abs(front)) > 1.05
        or np.mean(abs(np.interp(T, [0, 1], front) - pos[0]) < 0.22) < 0.72
    ):
        return
    moves = [0.0, 0.0]
    for j in (1, 2):
        # Compare whole straight returns. Individual maxima can jump between
        # a gutter, foliage and a second shadow even when the rim is unbroken.
        score = np.median(edge[j], axis=0) + 0.12 * np.median(step[j], axis=0) - 0.055 * abs(OFF)
        best = int(score.argmax())
        offset = OFF[best]
        agree = (edge[j, :, best] > 0.40) & (np.max(drop[j], axis=1) > 0.50)
        # Permit an inward trim at a strongly supported rim. Never expand
        # out to the shadow of a fascia if the heights disagree.
        bound = 1.0 if offset < 0 else 0.34
        if (
            0.20 <= abs(offset) <= 0.80
            and agree.mean() >= 0.68
            and min(agree[:8].sum(), agree[-8:].sum()) >= 4
            and np.median(abs(height[j] - offset)) <= bound
            and score[best] > score[8] + 0.12
            and np.median(edge[j, :, best]) > 0.48
        ):
            moves[j - 1] = float(offset)
    return front, moves


def adjust(p, q, g, near, seams, signals):
    fit = estimate(*signals)
    if fit is None:
        return
    front, moves = fit
    o, u, v, span, (lo, hi, d) = frame(p, q["edge"], q["part"], g)
    if lo < -0.01 or hi > span + 0.01 or max(abs(np.array(moves))) > 0.8:
        return
    left, right = max(0, lo - moves[0]), min(span, hi + moves[1])
    # Intersection of independently fitted side rails with the common front line.
    depths = d + front[0] + (np.array([left, right]) - lo) * np.diff(front)[0] / (hi - lo)
    if min(depths) < 1.85 or right - left < 2.45 or abs(np.diff(depths)[0]) > 0.33 * (right - left):
        return
    box = (
        o
        + np.array([[left, 0], [left, depths[0]], [right, depths[1]], [right, 0]])
        @ np.stack([u, v])
        / g
    )
    full = draw(p, q["edge"], box)
    if full is None or clearance(p, box, g, near, seams) not in ("clear", "remote"):
        return
    patch = Polygon(box)
    if patch.symmetric_difference(Polygon(q["part"])).area > 0.24 * patch.area:
        return
    return dict(
        part=box.tolist(),
        outline=list(full.exterior.coords),
        frontChangeM=(depths - d).tolist(),
        sideChangeM=[float(lo - left), float(right - hi)],
    )


def measure(p, rgb, z, g, near, seams, q):
    c, h = strips(p, rgb, z, g, q)
    cues, *signals = profile(c, h)
    patch = Polygon(q["part"])
    gap = min((n.distance(patch) * g for n in near), default=100.0)
    return dict(cues=cues, distance=min(100.0, gap), fit=adjust(p, q, g, near, seams, signals))
