"""Blindly locate gable-step reference candidates in gridded cross-sections of the later flight."""

import numpy as np
from scipy.spatial import cKDTree
from shapely import contains_xy

from . import gable_survey_checks as survey


def crest_tracks(t, d, height, at, sign):
    # Look for a longitudinally level local maximum in at least 6 of 8
    # cross-sections. Absolute elevation and brightness alone cannot supply a ridge.
    idx = np.rint((at + sign * np.arange(1.0, 4.51, 0.5) - t[0]) / 0.25).astype(int)
    if idx.min() < 0 or idx.max() >= len(t):
        return []
    h = height[idx]
    left = h[:, 4:-4] - h[:, :-8]
    right = h[:, 4:-4] - h[:, 8:]
    both = (left > 0.095) & (right > 0.095)
    tracks = []
    for j in np.flatnonzero(both.sum(0) >= 6):
        k = np.flatnonzero(both[:, j])
        stem = h[k, j + 4]
        if np.ptp(stem) > 0.39 or abs(np.polyfit(t[idx[k]], stem, 1)[0]) > 0.105:
            continue
        prominence = np.median(np.minimum(left[k, j], right[k, j]))
        tracks.append((prominence, d[j + 4]))
    chosen = []
    for _, x in sorted(tracks, reverse=True):
        if all(abs(x - other) > 0.85 for other in chosen):
            chosen.append(x)
    return chosen


def candidates(roof, g, xyz):
    """Only footprint dimensions and the later laser returns enter this reference search."""
    if len(xyz) < 70:
        return []
    ring = np.asarray(roof.simplify(0.34 / g).exterior.coords) * g
    sides = np.diff(ring, axis=0)
    v = sides[np.argmax(np.linalg.norm(sides, axis=1))]
    v = v / np.linalg.norm(v)
    tree = cKDTree(xyz[:, :2])
    found = []
    for u in (v, survey.geometry.perpendicular(v)):
        n = survey.geometry.perpendicular(u)
        t = np.arange(np.floor((ring @ u).min()), np.ceil((ring @ u).max()) + 0.01, 0.25)
        d = np.arange(np.floor((ring @ n).min()), np.ceil((ring @ n).max()) + 0.01, 0.25)
        grid = t[:, None, None] * u + d[None, :, None] * n
        distances, ix = tree.query(grid.reshape(-1, 2), k=5)
        heights = np.median(xyz[ix, 2], axis=1).reshape(len(t), len(d))
        heights[
            (distances[:, 2] > 0.46).reshape(heights.shape)
            | ~contains_xy(roof, grid[:, :, 0] / g, grid[:, :, 1] / g)
        ] = np.nan
        for at in sorted({round(x * 2) / 2 + shift for x in ring @ u for shift in (-0.5, 0, 0.5)}):
            neg = crest_tracks(t, d, heights, at, -1)
            pos = crest_tracks(t, d, heights, at, 1)
            for a in neg:
                for b in pos:
                    if not 0.8 <= abs(a - b) <= 7.5:
                        continue
                    aa = np.array([(at - 4.65) * u + a * n, at * u + a * n])
                    bb = np.array([at * u + b * n, (at + 4.65) * u + b * n])
                    found.append((aa / g, bb / g))
    return found


def visible_candidates(roof, g, xyz, image):
    """Independently verify both crests and the physical jump, then check the photo at that cut."""
    found = []
    for a, b in candidates(roof, g, xyz):
        join = survey.blind_join(a * g, b * g, xyz)
        if not join["verified"]:
            continue
        edge = np.asarray(join["edge"])
        u, length = survey.geometry.unit(edge)
        n = survey.geometry.perpendicular(u)
        xy = edge[0] + np.linspace(0.08, 0.92, 17)[:, None] * length * u
        contrast = float(np.median(abs(image.sample(xy + 0.30 * n) - image.sample(xy - 0.30 * n))))
        if contrast >= 8:
            found.append((len(join["jumps"]) + 0.025 * min(contrast, 60), edge.mean(0), a, b))
    kept = []
    for _, centre, a, b in sorted(found, key=lambda item: -item[0]):
        if all(np.linalg.norm(centre - other) > 1.7 for other, _, _ in kept):
            kept.append((centre, a, b))
    return [(a, b) for _, a, b in kept]
