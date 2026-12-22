"""Fit the two returns and the front of a lower roof along its true eave axes."""

import cv2
import numpy as np
from shapely import Polygon

from .roof_lower_selection import draw

SHIFTS = np.round(np.arange(-2.4, 2.401, 0.10), 2)
APERTURE = np.array([-1.45, -1.0, -0.70, -0.45, -0.25, -0.13, 0.13, 0.25, 0.45, 0.70, 1.0, 1.45])


def frame(p, index, q, g):
    # Same counterclockwise perimeter convention as draw().
    z = np.asarray(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        z = z[::-1]
    a, b = z[index], z[(index + 1) % len(z)]
    length = np.linalg.norm(b - a)
    if length < 1e-6:
        raise ValueError("No anchor")
    u = (b - a) / length
    v = u[::-1] * [1, -1]
    x = (np.asarray(q) - a) * g
    return a, u, v, length * g, np.array([x[0] @ u, x[3] @ u, x[1] @ v])


def rectangle(origin, u, v, dims, g):
    left, right, depth = dims
    a = origin + left * u / g
    d = origin + right * u / g
    return np.stack([a, a + depth * v / g, d + depth * v / g, d])


def profiles(rgb, surface, origin, spacing, q, g):
    """Oriented strips in meters. Sample inwards to outwards at each of three edges."""
    a, b, c, d = np.asarray(q)
    width = np.linalg.norm(d - a) * g
    depth = np.linalg.norm(b - a) * g
    if width < 1 or depth < 1 or spacing <= 0:
        return
    u, v = (d - a) * g / width, (b - a) * g / depth
    starts = np.array([a, d, b])
    ends = np.array([b, c, c])
    outward = np.array([-u, u, v])
    # The bright upper wall and the two corners are unreliable evidence.
    f = np.linspace(0.16, 0.84, 21)[None, :, None]
    rails = starts[:, None] + f * (ends - starts)[:, None]
    shift = (SHIFTS[:, None] + APERTURE[None]).reshape(-1)
    pts = rails[:, None] + shift[None, :, None, None] * outward[:, None, None] / g
    core = (
        a
        + np.linspace(0.22, 0.78, 11)[:, None, None] * (b - a)
        + np.linspace(0.18, 0.82, 17)[None, :, None] * (d - a)
    )
    loc = np.vstack([pts.reshape(-1, 2), core.reshape(-1, 2)])

    def read(img, grid):
        # Use rows shorter than OpenCV's 32767 pixel remap limit.
        grid = grid.astype("f4")

        def remap(z):
            return cv2.remap(
                img, z[:, None, :], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )[:, 0]

        return np.concatenate([remap(x) for x in np.array_split(grid, 2)])

    colors = read(rgb, loc).astype("f4") / 255.0
    height = read(surface, ((loc + 0.5) * g + origin) / spacing - 0.5)
    count = core.shape[0] * core.shape[1]
    mid = height[-count:]
    if not np.isfinite(mid).all() or np.ptp(mid) > 100:
        return
    peak = np.median(mid)
    band = height[:-count].reshape(3, len(SHIFTS), len(APERTURE), -1) - peak
    col = colors[:-count].reshape(*band.shape, 3)
    valid = (np.isfinite(band) & (np.abs(band) < 50)).all((2, 3))
    valid &= (
        (np.minimum(pts, np.array(rgb.shape[:2][::-1]) - 1 - pts) >= 0)
        .all(-1)
        .reshape(band.shape)
        .all((2, 3))
    )
    z = np.nan_to_num(band).clip(-8, 8)
    colour = col.mean(-1)
    tone = col - colour[..., None]

    def norm(x):
        return np.sqrt((x * x).sum(-1))

    feats = []

    def avg(*values):
        for value in values:
            feats.append(value.mean(-1))

    # Include both near-edge and conflict evidence from deeper inside the section.
    for i in (4, 2, 0):
        j = -i - 1
        inner = z[:, :, i]
        outer = z[:, :, j]
        drop = inner - outer
        a1 = np.abs(inner)
        diff = norm(col[:, :, i] - col[:, :, j])
        bright = colour[:, :, i] - colour[:, :, j]
        hue = norm(tone[:, :, i] - tone[:, :, j])
        avg(
            (a1 < 0.55),
            (outer < -0.9),
            drop.clip(-2, 4),
            (drop > 1.25),
            (drop > 0.65) & (a1 < 0.55),
            diff.clip(0, 0.45),
            diff > 0.10,
            bright,
            abs(bright),
            hue.clip(0, 0.15),
        )
        feats.extend([drop.std(-1), bright.std(-1)])
    sharp = np.abs(colour[:, :, 5] - colour[:, :, 6])
    full = colour[:, :, 4] - colour[:, :, 7]
    avg(
        sharp,
        sharp > 0.07,
        sharp > 0.15,
        abs(full),
        abs(full) > 0.09,
        np.abs(z[:, :, 5]),
        z[:, :, 5] - z[:, :, 6],
        (z[:, :, 4] - z[:, :, 7] > 0.65) & (abs(full) > 0.10),
    )

    def drifts(signal):
        a1 = np.abs(signal[:, :, 2] - signal[:, :, 5])
        b1 = np.abs(signal[:, :, 6] - signal[:, :, 9])
        avg(
            a1,
            b1,
            np.abs(signal[:, :, 1] - signal[:, :, 4]),
            np.abs(signal[:, :, 7] - signal[:, :, 10]),
        )

    drifts(z)
    drifts(colour)
    # Compare the proposed inside colour to an interior strip on the same transect.
    for i in (3, 8):
        avg(norm(col[:, :, i] - col[:, :, 1]), np.abs(z[:, :, i]), np.abs(tone[:, :, i, :, 1]))
    near = norm(col[:, :, 4] - col[:, :, 7])
    # Independent signed and unsigned edge support. Outward shadow is allowed,
    # a strong texture line inside an otherwise flat surface is weak evidence.
    crisp = np.minimum(near / 0.19, 1).mean(-1)
    drop = z[:, :, 3] - z[:, :, 8]
    strength = np.minimum(np.maximum(drop, 0) / 1.6, 1).mean(-1)
    support = np.mean((np.abs(z[:, :, 2]) < 0.65) & (z[:, :, 10] < -1.15), axis=-1)
    feats.extend([crisp, strength, support])
    for values in (crisp, strength, support):
        maximum = values.max(1, keepdims=True)
        feats.extend([values / (maximum + 0.01), values - maximum])
    raw = np.stack(feats, axis=-1)
    return raw.astype("f4"), valid


def tree_predict(x, trees):
    """Compact numeric weights. No pickle or Python-object deserialization."""
    a = np.atleast_2d(x)
    t = np.zeros(len(a))
    for root, nodes in zip(trees["root"], trees["depth"], strict=True):
        k = np.full(len(a), root, dtype=int)
        for _ in range(nodes):
            feature = trees["feature"][k]
            kid = trees["left"][k]
            k = np.where(
                kid < 0,
                k,
                np.where(
                    a[np.arange(len(a)), feature] <= trees["threshold"][k], kid, trees["right"][k]
                ),
            )
        t += trees["value"][k]
    return t / len(trees["root"])


def fit(p, index, q, g, features, valid, signal):
    a, u, v, width, d = frame(p, index, q, g)
    lo, hi, dep = d
    adjust = np.array([-1.0, 1.0, 1.0])
    limits = np.array([lo, width - hi, 12 - dep])
    valid = valid & (SHIFTS <= limits[:, None] + 1e-6)
    valid &= SHIFTS >= -np.minimum([hi - lo, hi - lo, dep], [4.0, 4.0, 3.5])[:, None] * 0.5
    # Sample a return only when the high-resolution edge and the independent
    # height drop agree. Unsupported or ambiguous shifts leave the seed untouched.
    crisp, strength, plateau = features[:, :, -9:-6].transpose(2, 0, 1)
    physical = np.sqrt(strength * plateau)
    score = 0.55 * signal + 0.23 * crisp + 0.22 * physical - 0.035 * np.abs(SHIFTS)
    score = np.where(valid, score, -2.0)
    centre = len(SHIFTS) // 2
    best = score.argmax(1)
    idx = np.arange(3)
    change = score[idx, best] - score[:, centre]
    strong = (
        (plateau[idx, best] >= 0.48)
        & (strength[idx, best] >= 0.30)
        & (crisp[idx, best] >= 0.23)
        & (score[idx, best] > 0.35)
        & (change >= 0.055)
    )
    chosen = np.where(strong, best, centre)
    shifts = SHIFTS[chosen]
    new = d + shifts * adjust
    new[0] = max(0, new[0])
    new[1] = min(width, new[1])
    if new[1] - new[0] < 1.7 or new[2] < 1:
        return
    ring = rectangle(a, u, v, new, g)
    shape = draw(p, index, ring)
    if shape is None:
        return
    original = Polygon(q)
    added = Polygon(ring)
    if added.intersection(original).area < 0.63 * max(added.area, original.area):
        return
    strength_vector = np.stack(
        [
            signal[idx, chosen],
            crisp[idx, chosen],
            strength[idx, chosen],
            plateau[idx, chosen],
            score[idx, chosen],
            np.abs(shifts),
            change,
        ],
        axis=1,
    )
    z = np.r_[
        np.minimum(*strength_vector[:2]),
        np.maximum(*strength_vector[:2]),
        strength_vector[2],
        new[1] - new[0],
        new[2],
        (new[1] - new[0]) / width,
        added.area * g * g,
    ]
    return dict(
        outline=list(shape.exterior.coords),
        part=list(added.exterior.coords),
        ring=ring.tolist(),
        shift=shifts.tolist(),
        support=z,
        extent=new.tolist(),
        position=d.tolist(),
    )
