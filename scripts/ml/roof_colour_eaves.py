"""Photo-space eave suggestions. Align to the tile-to-background boundary.

All inputs and outputs use original image pixels. Never change the survey registration.
"""

import numpy as np
from shapely.geometry import Polygon

from .roof_level_support import mag, sample
from .roof_missing_wings import unit


def profile(rgb, g, a, b):
    u = unit(b - a)
    v = u[::-1] * [1, -1]
    length = mag(b - a) * g
    t = np.linspace(0.12, length - 0.12, int(np.ceil(length / 0.12)))
    h = np.arange(-1.1, 1.31, 0.05)
    centre = a + t[:, None] * u / g

    def pixels(s):
        return sample(rgb, centre[:, None] + v * (s[:, None] / g))

    # Compare a local interior colour with the material on both sides
    # of a candidate edge. Normalised colour reduces the impact of shading.
    def channels(x):
        light = x.mean(-1, keepdims=True)
        return np.concatenate((light, (x - light) / (0.22 + light) * 2), axis=-1)

    base = channels(np.median(pixels(np.array([-1.55, -1.35, -1.15])), axis=1))[:, None]
    inner = channels(pixels(h - 0.18))
    outer = channels(pixels(h + 0.18))
    diff = mag(outer - inner)
    d1 = mag(inner - base)
    d2 = mag(outer - base)
    # The far side of a wall or shadow should not outscore the first
    # sustained break in the roof material.
    strength = np.minimum(diff, 0.7) * np.exp(-2 * d1)
    strength *= np.clip(0.5 + 2 * (d2 - d1), 0, 1)
    strength *= np.clip(0.75 + 2 * (mag(channels(pixels(h + 0.36)) - base) - d1), 0, 1)
    # Suppress individual skylights, tile rows and cars.
    smooth = (strength + np.roll(strength, 1, axis=0) + np.roll(strength, -1, axis=0)) / 3
    j = (smooth - 0.018 * abs(h)).argmax(1)
    return t, h[j], smooth[np.arange(len(t)), j], smooth, h


def adjustments(t, d, c):
    strong = c >= 0.22
    # A long run of roofing continuing across the proposed boundary.
    h = np.median(d[strong]) if strong.any() else 0.0
    if 0.34 <= h <= 1.12 and np.mean(strong & (abs(d - h) < 0.24)) >= 0.60:
        return float(h), None
    # A recessed eave requires a sustained inner line between two aligned ends.
    j = np.flatnonzero(strong & (d < -0.32))
    for run in np.split(j, np.where(np.diff(j) > 3)[0] + 1):
        if len(run) < 10:
            continue
        lo, hi = run[0], run[-1]
        off = float(np.median(d[run]))
        if not 1.45 < t[hi] - t[lo] < 0.6 * t[-1] or not -0.96 < off < -0.32:
            continue
        if len(run) < 0.78 * (hi - lo + 1) or np.mean(abs(d[run] - off) < 0.15) < 0.8:
            continue
        sides = strong & (abs(d) < 0.19)
        if min(np.sum(sides[:lo]), np.sum(sides[hi + 1 :])) < 10:
            continue
        return 0.0, [float(t[lo] - 0.06), float(t[hi] + 0.06), off]
    return 0.0, None


def trace(p, rgb, g, *, neighbours=(), seams=()):
    """Optional photo comparison. Do not use it as a replacement measured boundary."""
    if (
        rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
        or not p.is_valid
        or p.geom_type != "Polygon"
        or p.interiors
        or p.is_empty
        or not np.isfinite(g)
        or g <= 0
    ):
        return
    pts = np.array(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        pts = pts[::-1]
    if (np.minimum(pts, np.array(rgb.shape[:2][::-1]) - 1 - pts) * g < 1.8).any():
        return
    sides = np.roll(pts, -1, 0) - pts
    if np.min(mag(sides)) < 1e-6:
        return
    u = unit(sides)
    v = u[:, ::-1] * [1, -1]
    offsets = np.zeros(len(pts))
    notes = []
    for i, a in enumerate(pts):
        length = float(mag(sides[i]) * g)
        report = dict(index=i, lengthM=length, shiftM=0.0, inset=None)
        notes.append(report)
        if length < 5.5:
            continue
        if max(abs(u[i] @ u[i - 1]), abs(u[i] @ u[(i + 1) % len(u)])) > 0.25:
            continue
        t, d, c, _, _ = profile(rgb, g, a, a + sides[i])
        h, step = adjustments(t, d, c)
        offsets[i] = h
        signal = c >= 0.22
        after = np.full(len(t), h)
        if step:
            after[(t > step[0]) & (t < step[1])] = step[2]
        report.update(shiftM=h, inset=step, samples=int(signal.sum()), support=float(signal.mean()))
        if signal.any():
            report.update(
                beforeM=float(np.median(abs(d[signal]))),
                afterM=float(np.median(abs(d[signal] - after[signal]))),
            )
    if not offsets.any() and not any(r["inset"] for r in notes):
        return
    shape = []
    for i, a in enumerate(pts):
        normals = v[[i - 1, i]]
        movement = offsets[[i - 1, i]]
        vertex = a + np.linalg.solve(normals, movement) / g if movement.any() else a
        shape.append(vertex)
        if step := notes[i]["inset"]:
            lo, hi, depth = step
            A = a + lo * u[i] / g
            B = a + hi * u[i] / g
            shape.extend([A, A + depth * v[i] / g, B + depth * v[i] / g, B])
    ring = Polygon(shape)
    if not ring.is_valid or ring.interiors or ring.symmetric_difference(p).area > p.area * 0.18:
        return
    change = ring.symmetric_difference(p)
    if any(change.distance(z) * g < 0.25 for z in neighbours) or any(
        change.intersects(s) for s in seams
    ):
        return
    return dict(outline=list(ring.exterior.coords), edges=notes, review=True, scope="image only")
