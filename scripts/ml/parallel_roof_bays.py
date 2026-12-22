"""Find repeated roof bays by measuring signed colour transitions across the whole roof."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from shapely.affinity import scale
from shapely.geometry import LineString
from shapely.geometry.polygon import orient

from .intersecting_pitch_evidence import cross, units
from .roof_terrace_evidence import RoofImage

EMPTY = np.empty((0, 2, 2))


def runs(shape, rim, axis):
    normal = axis[::-1] * [-1, 1]
    xy = rim[:, 0]
    stride = 0.12
    stop = xy @ normal
    grid = np.arange(stop.min() + 0.8, stop.max() - 0.8, stride)
    if len(grid) < 12:
        return EMPTY, np.empty(0)
    about = np.asarray(shape.centroid.coords[0])
    centres = about + (grid - about @ normal)[:, None] * normal
    edge = rim[:, 1] - rim[:, 0]
    den = cross(axis, edge)
    safe = np.where(abs(den) > 1e-5, den, 1.0)
    delta = rim[None, :, 0] - centres[:, None]
    t = cross(delta, edge) / safe
    q = cross(delta, axis) / safe
    hit = (abs(den) > 1e-5) & (q >= 0) & (q < 1)
    # Only uninterrupted runs between two eaves. Exclude courtyards and stepped cuts.
    valid = hit.sum(1) == 2
    start = np.min(np.where(hit, t, np.inf), axis=1)
    end = np.max(np.where(hit, t, -np.inf), axis=1)
    valid &= (end - start >= 5.0) & (end - start <= 60)
    i = np.flatnonzero(valid)
    return centres[i, None] + np.stack((start[i], end[i]), axis=1)[:, :, None] * axis, grid[i]


def nearest(steps):
    positive = steps[steps > 0]
    return float(positive.min() * 0.12) if len(positive) else 30.0


def observe(photo, roof, g):
    shape = orient(scale(roof, xfact=g, yfact=g, origin=(0, 0)), sign=1)
    rect = shape.minimum_rotated_rectangle
    if shape.area < 90 or shape.area / rect.area < 0.60:
        return EMPTY, np.empty((0, 0), np.float32)
    rim = np.stack((shape.exterior.coords[:-1], shape.exterior.coords[1:]), axis=1)
    axis = units(np.diff(np.array(rect.exterior.coords)[:3], axis=0))
    from .first_valley_junctions import outside_shade

    view = RoofImage(photo, roof, g)
    sun = outside_shade(view, rim, g)
    candidates = []
    matrices = []
    anchor = 0
    inside = shape.buffer(0.001)
    for u in axis:
        if u[0] < 0 or abs(u[0]) < 1e-8 and u[1] < 0:
            u = -u
        n = u[::-1] * [-1, 1]
        p, grid = runs(shape, rim, u)
        if len(p) < 30:
            continue
        for group in np.split(np.arange(len(p)), np.flatnonzero(np.diff(grid) > 0.13) + 1):
            if len(group) < 30:
                continue
            path = p[group]
            loc = (path / g - view.origin) * view.scale
            gray = view.sample(view.gray, loc, [0], 25)[:, :, 0]
            strip = gaussian_filter1d(gray, 1.25, axis=0, mode="nearest")
            med = np.median(strip, axis=1)
            # Robust to chimneys and plant because the sign must persist across stations.
            mid = gaussian_filter1d(med, 1.9, mode="nearest")
            derivative = np.gradient(mid)
            strength = abs(derivative)
            peaks, _ = find_peaks(strength, prominence=1.1, distance=9)
            peaks = peaks[(peaks >= 7) & (peaks < len(group) - 7)]
            if len(peaks) < 3:
                continue
            signed = np.sign(derivative[peaks])
            spans = np.linalg.norm(path[:, 1] - path[:, 0], axis=1)
            for ix, k in enumerate(peaks):
                same = peaks[signed == signed[ix]]
                distances = (same - k) * 0.12
                near = abs(distances) > 1.25
                offsets = abs(distances[near])
                other = peaks[signed != signed[ix]]
                if not len(offsets) or not len(other):
                    continue
                cycle = offsets.min()
                other_gaps = abs(other - k) * 0.12
                if cycle > 24 or other_gaps.min() > cycle * 1.05:
                    continue
                anchor += 1
                bound = min(1.68, 0.24 * cycle)
                for delta_index in range(-int(bound / 0.24) * 2, int(bound / 0.24) * 2 + 1, 2):
                    j = k + delta_index
                    if not 4 <= j < len(group) - 4 or not inside.covers(LineString(path[j])):
                        continue
                    row = [
                        spans[j],
                        shape.area / rect.area,
                        n[0],
                        n[1],
                        len(peaks),
                        len(same),
                        len(offsets),
                        cycle,
                        other_gaps.min(),
                        strength[k],
                        derivative[k],
                        derivative[k] * n[0],
                        derivative[k] * n[1],
                        derivative[k] * float(n @ sun),
                        np.std(strength),
                        np.median(strength[peaks]),
                        np.std(strength[peaks]),
                        med[j],
                        np.std(gray[j]),
                    ]
                    for width in (2, 4, 8, 14, 22):
                        left = strip[max(0, j - width)]
                        right = strip[min(len(strip) - 1, j + width)]
                        d = right - left
                        bottom = np.minimum(left, right) - strip[j]
                        row.extend(
                            [
                                np.median(d),
                                np.quantile(d, 0.2),
                                np.quantile(d, 0.8),
                                np.mean(np.sign(d) == signed[ix]),
                                np.median(bottom),
                                np.mean(bottom > 4),
                                np.median(d) * n[0],
                                np.median(d) * n[1],
                            ]
                        )
                    for side in (-1, 1):
                        same_side = (same - k) * side
                        other_side = (other - k) * side
                        row.extend(
                            [nearest(same_side), nearest(other_side), float(np.sum(same_side > 0))]
                        )
                    distance = delta_index * 0.12
                    row.extend(
                        [
                            distance * signed[ix],
                            abs(distance),
                            distance * n[0],
                            distance * n[1],
                            med[k] - med[j],
                            strength[j],
                            anchor,
                        ]
                    )
                    candidates.append(path[j])
                    matrices.append(row)
    if not candidates:
        return EMPTY, np.empty((0, 0), np.float32)
    return np.asarray(candidates), np.asarray(matrices, dtype=np.float32)


def bank_features(features):
    """Summarise spacing, illumination and the opposite crest across one set of parallel eaves."""
    # Use one unshifted profile per seam. Repeated sample offsets do not add evidence.
    centres = features[:, -6] == 0.0
    for n in np.unique(features[:, 2:4], axis=0):
        aligned = (features[:, 2:4] @ n) > 0.996
        for polarity in (-1, 1):
            bank = aligned & (np.sign(features[:, 10]) == polarity)
            group = features[bank & centres]
            if not len(group):
                continue
            opposite = features[aligned & ~bank & centres]
            row = [len(group), len(opposite), len(group) / (1 + len(opposite))]
            for j in (0, 1, 7, 8, 9, 11, 12, 13, 16, 17, 18, 22, 23, 25, 26, 31, 56, 57):
                v = group[:, j]
                other = np.median(opposite[:, j]) if len(opposite) else 0.0
                row.extend((np.median(v), np.std(v), np.median(v) - other))
            yield bank, row
