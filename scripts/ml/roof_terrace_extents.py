"""Follow a measured level change to the end of its supported run and resolve two lips of one wall."""

import cv2
import numpy as np
from shapely import contains_xy
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points

from .roof_terrace_relief import Relief


def spans(roof, g, paths, surface):
    if not len(paths):
        return np.empty((0, 2, 2))
    relief = Relief(surface, roof, g)
    d = paths[:, 1] - paths[:, 0]
    length = np.linalg.norm(d, axis=1)
    u = d / length[:, None]
    mid = paths.mean(axis=1)
    n = u[:, ::-1] * [-1, 1]
    # A seed can be on either lip of the upstand. Locate the strongest interior
    # change across its width before following it along the roof.
    centres = (
        mid[:, None, None] + np.linspace(-0.32, 0.32, 7)[None, :, None, None] * d[:, None, None]
    )
    bins = np.linspace(-0.96, 0.96, 9)
    xy = centres + n[:, None, None] * (bins / g)[None, None, :, None]
    z = relief.sample(xy)
    dif = np.diff(z, axis=2)
    grad = np.abs(np.nan_to_num(np.median(dif, axis=1)))
    power = grad.max(axis=1)
    threshold = power[:, None] * 0.70
    response = np.where(grad >= threshold, grad, 0)
    off = (response * ((bins[1:] + bins[:-1]) / 2)).sum(axis=1) / np.maximum(
        response.sum(axis=1), 0.001
    )
    mid = mid + off[:, None] * n / g
    # Quantize parallel seeds by heading and signed ground offset; keep the longest supported seed.
    good = np.flatnonzero((power > 0.18) & (length * g >= 1.65))
    chosen = []
    keys = set()
    origin = np.asarray(roof.centroid.coords[0])
    for i in good[np.argsort(-length[good] * np.minimum(power[good], 2))]:
        ang = np.arctan2(u[i, 1], u[i, 0]) % np.pi
        normal = np.array([-np.sin(ang), np.cos(ang)])
        key = (round(ang / 0.065), round((mid[i] - origin) @ normal * g / 0.32))
        if key not in keys:
            keys.add(key)
            chosen.append(i)
        if len(chosen) >= 60:
            break
    if not chosen:
        return np.empty((0, 2, 2))
    u, n, mid = u[chosen], n[chosen], mid[chosen]
    reach = min(90, np.linalg.norm(np.subtract(roof.bounds[2:], roof.bounds[:2])) * g)
    interval = 0.28
    along = np.arange(-reach, reach + interval, interval)
    centre = mid[:, None] + along[None, :, None] * u[:, None] / g
    across = np.array([-1.15, -0.75, -0.4, 0, 0.4, 0.75, 1.15])
    q = centre[:, :, None] + n[:, None, None] * (across / g)[None, None, :, None]
    h = relief.sample(q)
    left = (h[:, :, 1] - h[:, :, 0]) / 0.40
    right = (h[:, :, 6] - h[:, :, 5]) / 0.40
    jump = h[:, :, 5] - h[:, :, 1] - 0.75 * (left + right)
    core = h[:, :, 4] - h[:, :, 2] - 0.4 * (left + right)
    mask = np.stack([contains_xy(roof, q[:, :, i, 0], q[:, :, i, 1]) for i in (1, 3, 5)])
    good = (
        mask.all(axis=0)
        & (np.minimum(abs(left), abs(right)) <= 0.30)
        & (abs(jump) > 0.42)
        & (abs(core) > 0.23)
        & (jump * core > 0)
    )
    kept = {}
    cover = roof.buffer(0.00015 / g)
    ring = np.asarray(roof.exterior.coords[:-1])
    for i in range(len(centre)):
        for sign in (1, -1):
            live = (good[i] & (jump[i] * sign > 0)).astype(np.uint8)
            live = (
                cv2.morphologyEx(live[None], cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))[0].astype(
                    bool
                )
                & mask[1, i]
            )
            cuts = np.flatnonzero(np.diff(np.r_[False, live, False]))
            for a, b in cuts.reshape(-1, 2):
                if interval * (b - a) < 1.68:
                    continue
                path = centre[i, [a, b - 1]].copy()
                for k in (0, 1):
                    end = path[k]
                    dst = np.linalg.norm(ring - end, axis=1) * g
                    if dst.min() <= 0.58:
                        path[k] = ring[np.argmin(dst)]
                    elif roof.boundary.distance(Point(end)) * g < 0.49:
                        path[k] = np.asarray(nearest_points(roof.boundary, Point(end))[0].coords[0])
                if np.linalg.norm(path[1] - path[0]) * g < 1.7 or not cover.covers(
                    LineString(path)
                ):
                    continue
                key = tuple(sorted(tuple(v) for v in np.rint(path * g / 0.24).astype(int)))
                kept.setdefault(key, path)
    return np.asarray(list(kept.values())).reshape(-1, 2, 2)


def same_wall(path, other, relief):
    """Two nearby parallel drawings share one transition unless the raster resolves two."""
    g = relief.g
    a, b = path
    u = (b - a) / np.linalg.norm(b - a)
    c, d = np.asarray(other)
    if abs(u @ ((d - c) / np.linalg.norm(d - c))) < 0.989:
        return False
    normal = u[::-1] * [-1, 1]
    oc = np.array([c - a, d - a])
    width = oc @ normal * g
    if max(abs(width)) > 1.45 or width[0] * width[1] < -0.03:
        return False
    lo, hi = sorted(oc @ u)
    p0, p1 = max(0.0, lo), min(np.linalg.norm(b - a), hi)
    if p1 - p0 < 0.70 * min(np.linalg.norm(b - a), np.linalg.norm(d - c)):
        return False
    line = (
        a
        + np.linspace(p0 + 0.08 * (p1 - p0), p1 - 0.08 * (p1 - p0), 11)[:, None] * u
        + normal * width.mean() / (2 * g)
    )
    offsets = np.arange(-2.0, 2.01, 0.20)
    h = relief.sample(line[:, None] + offsets[None, :, None] * normal / g)
    if np.isfinite(h).mean() < 0.93:
        return False
    # A shared crest in the normal derivative represents one upstand. A genuine
    # intermediate terrace produces two separated peaks with a flatter surface between.
    grad = np.abs(np.nanmedian(np.diff(h, axis=1), axis=0))
    peaks = (
        np.flatnonzero((grad[1:-1] >= grad[:-2]) & (grad[1:-1] > grad[2:]) & (grad[1:-1] > 0.13))
        + 1
    )
    if not len(peaks):
        return False
    main = int(peaks[np.argmax(grad[peaks])])
    if abs(offsets[main] + 0.10) > max(0.55, 0.5 * abs(width.mean()) + 0.3):
        return False
    for peak in peaks:
        if abs(peak - main) * 0.20 < 0.55 or grad[peak] < 0.24 * grad[main]:
            continue
        left, right = sorted((main, peak))
        if grad[left : right + 1].min() < 0.62 * min(grad[peak], grad[main]):
            return False
    return True


def features(p, roof, g, surface):
    h = Relief(surface, roof, g)
    z = h.features(p)
    rim = np.asarray(roof.exterior.coords[:-1])
    dist = np.linalg.norm(p[:, :, None] - rim, axis=3).min(axis=2) * g
    eave = np.asarray([[roof.boundary.distance(Point(v)) * g for v in path] for path in p])
    lengths = np.linalg.norm(p[:, 1] - p[:, 0], axis=1) * g
    return np.column_stack(
        [
            z,
            np.log1p(lengths),
            dist.min(axis=1),
            dist.max(axis=1),
            eave.min(axis=1),
            eave.max(axis=1),
            lengths / (np.sqrt(roof.area) * g),
        ]
    )


def corroboration(original, scores, runs, run_scores, g):
    """Require relative direction, position and both independently located endpoints to agree."""
    if not len(original) or not len(runs):
        return np.zeros(len(original))
    a = original * g
    b = runs * g
    du = a[:, 1] - a[:, 0]
    dv = b[:, 1] - b[:, 0]
    u = du / np.linalg.norm(du, axis=1)[:, None]
    v = dv / np.linalg.norm(dv, axis=1)[:, None]
    aligned = abs(u @ v.T) > 0.985
    ends = np.minimum(
        np.linalg.norm(a[:, None] - b[None], axis=3).max(axis=2),
        np.linalg.norm(a[:, None] - b[None, :, ::-1], axis=3).max(axis=2),
    )
    offset = np.abs(
        np.einsum(
            "nki,ni->nk", b.mean(axis=1)[None] - a.mean(axis=1)[:, None], u[:, ::-1] * [-1, 1]
        )
    )
    ok = aligned & (offset <= 0.44) & (ends <= 1.25)
    best = np.where(ok, run_scores[None], 0).max(axis=1)
    return np.sqrt(best * scores)
