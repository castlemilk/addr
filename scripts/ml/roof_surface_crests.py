"""Locate level crests at intersections of two measured roof planes without an input roof line."""

from itertools import groupby

import numpy as np
from scipy.spatial import cKDTree
from shapely import contains_xy

from . import roof_offset_gable_steps as steps

base = steps.base
unit = steps.unit
normal = steps.normal
SPACING = 0.32
FEATURES = (
    *base.FEATURES,
    "quarter_contrast",
    "median_contrast",
    "lit_fraction",
    "consistent_polarity",
)


class Planes:
    """Local planes estimated at the original returns. XY and elevation are in metres."""

    def __init__(self, xyz):
        self.xyz = xyz
        self.tree = cKDTree(xyz[:, :2])
        distances, indices = self.tree.query(xyz[:, :2], k=min(24, len(xyz)))
        nearby = xyz[indices]
        xy = nearby[:, :, :2] - xyz[:, None, :2]
        dz = nearby[:, :, 2] - xyz[:, None, 2]
        design = np.concatenate((xy, np.ones((*xy.shape[:2], 1))), axis=2)
        weights = np.maximum(0.0, 1 - (distances / 1.20) ** 2)

        def fit(w):
            basis = design * w[:, :, None]
            gram = basis.transpose(0, 2, 1) @ design + 1.0e-6 * np.eye(3)
            rhs = np.einsum("nki,nk->ni", basis, dz)
            return np.linalg.solve(gram, rhs[..., None])[..., 0]

        coefs = fit(weights)
        errors = abs(dz - np.einsum("nki,ni->nk", design, coefs))
        retained = weights * (errors <= np.maximum(0.075, 2.5 * np.median(errors, axis=1))[:, None])
        self.coefs = fit(retained)
        errors = abs(dz - np.einsum("nki,ni->nk", design, self.coefs))
        self.valid = ((retained > 0).sum(1) >= 9) & (np.quantile(errors, 0.72, axis=1) < 0.115)

    def sample(self, xy):
        shape = xy.shape[:-1]
        query = xy.reshape(-1, 2)
        distances, idx = self.tree.query(query, k=3)
        c = self.coefs[idx]
        dz = (c[:, :, :2] * (query[:, None, :] - self.xyz[idx, :2])).sum(2) + c[:, :, 2]
        weights = self.valid[idx] / (0.09 + distances) ** 2
        sums = weights.sum(1)
        weights = weights / np.maximum(sums[:, None], 1.0e-6)
        grad = np.einsum("qk,qkd->qd", weights, c[:, :, :2])
        height = (weights * (self.xyz[idx, 2] + dz)).sum(1)
        ok = (distances[:, 1] < 0.65) & (sums > 0)
        return grad.reshape((*shape, 2)), height.reshape(shape), ok.reshape(shape)


def bearings(ring):
    sides = np.diff(ring, axis=0)
    lengths = np.linalg.norm(sides, axis=1)
    available = []
    for idx in np.argsort(-lengths):
        if lengths[idx] < 3.5:
            break
        u = sides[idx] / lengths[idx]
        if all(abs(u @ v) < 0.981 for v in available):
            available.append(u)
        if len(available) == 5:
            break
    if available and not any(abs(available[0] @ v) < 0.18 for v in available):
        available.append(normal(available[0]))
    return available


def track_segments(t, d, positions, z, valid):
    """Join consecutive two-plane intersections only while their position and height agree."""
    open_tracks = []
    complete = []
    for i, at in enumerate(t):
        still = []
        for path in open_tracks:
            if at - path[-1][0] > 0.98:
                complete.append(path)
            else:
                still.append(path)
        open_tracks = still
        cells = np.flatnonzero(valid[i])
        peaks = []
        for _, group in groupby(enumerate(cells), key=lambda v: v[1] - v[0]):
            ix = [j for _, j in group]
            peaks.append((at, np.median(d[ix] + positions[i, ix]), np.median(z[i, ix])))
        matches = []
        for p, (_, x, height) in enumerate(peaks):
            for j, path in enumerate(open_tracks):
                _, prev_x, prev_h = path[-1]
                if abs(x - prev_x) < 0.53 and abs(height - prev_h) < 0.30:
                    matches.append((abs(x - prev_x) + 1.5 * abs(height - prev_h), p, j))
        claimed = set()
        used = set()
        for _, p, j in sorted(matches):
            if j not in used and p not in claimed:
                open_tracks[j].append(peaks[p])
                claimed.add(p)
                used.add(j)
        open_tracks.extend([p] for k, p in enumerate(peaks) if k not in claimed)
    return complete + open_tracks


def tracks(planes, roof, g):
    ring = np.asarray(roof.simplify(0.32 / g).exterior.coords) * g
    out = []
    for u in bearings(ring):
        n = normal(u)
        t = np.arange((ring @ u).min(), (ring @ u).max() + 0.01, SPACING)
        d = np.arange((ring @ n).min(), (ring @ n).max() + 0.01, SPACING)
        if len(d) < 9 or len(t) < 8:
            continue
        grid = t[:, None, None] * u + d[None, :, None] * n
        grad, h, valid = planes.sample(grid)
        valid &= contains_xy(roof, grid[:, :, 0] / g, grid[:, :, 1] / g)
        # Extrapolate a separate local plane from each flank; their actual
        # intersection estimates both the crest position and the crest height.
        k = 3
        width = k * SPACING
        left, right = grad[:, : -2 * k] @ n, grad[:, 2 * k :] @ n
        zleft = h[:, : -2 * k] + width * left
        zright = h[:, 2 * k :] - width * right
        delta = (zright - zleft) / np.maximum(left - right, 1.0e-6)
        peak = zleft + left * delta
        valid = (
            valid[:, : -2 * k]
            & valid[:, 2 * k :]
            & valid[:, k:-k]
            & (left > 0.11)
            & (right < -0.11)
            & (left < 1.75)
            & (right > -1.75)
            & (abs(delta) < 0.41)
            & (abs(h[:, k:-k] - peak) < 0.27)
            & (abs(grad[:, : -2 * k] @ u) < 0.22)
            & (abs(grad[:, 2 * k :] @ u) < 0.22)
        )
        for path in track_segments(t, d[k:-k], delta, peak, valid):
            if len(path) < 8:
                continue
            a, x, height = np.array(path).T
            distance = np.ptp(a)
            if distance < 2.45 or len(path) * SPACING < 0.68 * distance:
                continue
            slope, offset = np.polyfit(a - a.mean(), x, 1)
            error = abs(x - (offset + slope * (a - a.mean())))
            if (
                abs(slope) > 0.21
                or np.quantile(error, 0.85) > 0.21
                or abs(np.polyfit(a - a.mean(), height, 1)[0]) > 0.135
            ):
                continue
            ends = a[[0, -1]]
            line = ends[:, None] * u + (offset + slope * (ends - a.mean()))[:, None] * n
            out.append(line)
    return out


def light(image, p):
    u, length = unit(p)
    n = normal(u)
    xy = p.mean(0) + np.linspace(-0.42, 0.42, max(11, int(length / 0.24)))[:, None] * length * u
    left, mid, right = [image.sample(xy + n * offset) for offset in (-0.32, 0, 0.32)]
    diff = left - right
    contrast = np.maximum(abs(diff), abs(mid - 0.5 * (left + right)))
    if not np.isfinite(contrast).all():
        return np.zeros(4)
    return np.array(
        [
            np.quantile(contrast, 0.25),
            np.median(contrast),
            np.mean(contrast > 10),
            abs(np.sign(diff).mean()),
        ]
    )


def features(xyz, image, p):
    section = base.features(xyz, p)
    return None if section is None else np.r_[section, light(image, p)]


def registered(image, xyz, p):
    """Allow a small common shift only if the earlier planes still locate the imaged crest."""
    n = normal(unit(p)[0])
    raw = light(image, p)
    best = (raw[1] + 0.5 * raw[0], p)
    for off in (-0.42, -0.28, -0.14, 0.14, 0.28, 0.42):
        q = p + off * n
        photo = light(image, q)
        value = photo[1] + 0.5 * photo[0] - 22 * abs(off)
        if value > best[0] and photo[1] >= raw[1] + 4:
            best = (value, q)
    return best[1]
