"""Independently read transverse profiles from the second flight at five stations per aerial seam."""

from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from .. import roof_line_continuity as geometry

# Bin medians and station-to-station grades. This judge does not fit the detector's two-plane model.
OFFSETS = np.arange(-1.2, 1.201, 0.2)
KINDS = ("ridge", "hip", "valley")


def station(t, d, z, where, half):
    near = abs(t - where) <= half
    side, height = d[near], z[near]
    if len(side) < 18:
        return None
    zs = []
    for offset in OFFSETS:
        values = height[abs(side - offset) < 0.16]
        zs.append(np.median(values) if len(values) >= 2 else np.nan)
    zs = np.array(zs)
    if np.isfinite(zs).sum() < 10 or not np.isfinite(zs[4:9]).all():
        return None
    # Find the most prominent extremum, including off-axis peaks that would otherwise
    # be credited to a parallel mark drawn on a roof face.
    convex, concave = [], []
    for idx in range(2, len(zs) - 2):
        flank = zs[[max(0, idx - 4), min(len(zs) - 1, idx + 4)]]
        drops = zs[idx] - flank
        if np.isfinite(drops).all():
            convex.append((drops.min(), idx))
            concave.append(((-drops).min(), idx))
    if not convex:
        return None
    prominence, idx = max(convex)
    depth, mid = max(concave)
    if prominence >= 0.095 and abs(OFFSETS[idx]) <= 0.41 and prominence > depth:
        return 1, zs[idx], OFFSETS[idx]
    if depth >= 0.095 and abs(OFFSETS[mid]) <= 0.41 and depth > prominence:
        return 3, zs[mid], OFFSETS[mid]
    central = zs[3:10]
    valid = np.isfinite(central)
    if valid.sum() >= 6:
        x, y = OFFSETS[3:10][valid], central[valid]
        a, b = np.polyfit(x, y, 1)
        if np.max(abs(y - (a * x + b))) < 0.06:
            return 0, zs[6], 0.0
    return None


class Judge:
    def __init__(self, xyz, g):
        self.xyz = xyz
        self.g = g
        self.tree = cKDTree(xyz[:, :2])
        self.known = {}

    def profile(self, p):
        u, length = geometry.unit(p)
        if length < 1.65:
            return -1
        centre = p.mean(axis=0)
        indices = self.tree.query_ball_point(centre, np.hypot(length / 2 + 0.5, 1.45))
        cloud = self.xyz[indices]
        rel = cloud[:, :2] - p[0]
        along, across = rel @ u, rel @ np.array([-u[1], u[0]])
        readings = []
        for at in np.linspace(0.14, 0.86, 5) * length:
            v = station(along, across, cloud[:, 2], at, min(0.62, max(0.33, 0.12 * length)))
            if v is not None:
                readings.append((at, *v))
        if len(readings) < 3:
            return -1
        arr = np.asarray(readings)
        for label in (1, 3, 0):
            observations = arr[arr[:, 1] == label]
            if (
                len(observations) < max(3, 0.75 * len(arr))
                or np.ptp(observations[:, 0]) < 0.35 * length
            ):
                continue
            if label != 1:
                return label
            slopes = [
                (b[2] - a[2]) / (b[0] - a[0])
                for a, b in combinations(observations, 2)
                if b[0] - a[0] >= 0.25 * length
            ]
            grade = abs(float(np.median(slopes)))
            return 1 if grade <= 0.10 else 2 if 0.15 <= grade <= 0.85 else -1
        return -1

    def classify(self, lines):
        labels = []
        for line in lines:
            xy = np.asarray(line, float) * self.g
            key = min(xy.tobytes(), xy[::-1].tobytes())
            if key not in self.known:
                self.known[key] = self.profile(xy)
            labels.append(self.known[key])
        return np.asarray(labels, dtype=int)


def references(native, judge):
    """Merge overlapping marks of the same type only when their two optical edges coincide."""
    labels = judge.classify(native)
    out = {}
    for code, kind in enumerate(KINDS, 1):
        candidates = sorted(native[labels == code], key=lambda p: -geometry.unit(p)[1])
        selected = []
        for p in candidates:
            length = geometry.unit(p)[1]
            same = False
            for q in selected:
                band = geometry.overlap(p * judge.g, q * judge.g, 1.0, max_gap=0.46)
                if (
                    band is not None
                    and np.linalg.norm(band[0][-1] - band[0][0]) >= 0.76 * 0.72 * length * judge.g
                ):
                    same = True
                    break
            if not same:
                selected.append(p)
        out[kind] = [p.tolist() for p in selected]
    return out
