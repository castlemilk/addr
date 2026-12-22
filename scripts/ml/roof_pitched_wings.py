"""Fit the union of two measured gabled roofs, with four straight planes and finite eaves."""

from itertools import combinations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from shapely import affinity

from . import measured_valley_branches as terrain
from . import roof_plane_envelope as envelope


def propose(profile, roof):
    if profile.height is None:
        return None
    z, cell, mask = profile.height, profile.cell, profile.mask
    patches = terrain.planes(z, mask, cell)
    if len(patches) < 4:
        return None
    planes = np.array([p for p, _, _ in sorted(patches, key=lambda item: -item[2])[:10]])
    slopes = planes[:, :2]
    pitch = np.linalg.norm(slopes, axis=1)
    unit = slopes / np.maximum(pitch[:, None], 1e-9)
    pairs = [
        (i, j)
        for i, j in combinations(range(len(planes)), 2)
        if min(pitch[i], pitch[j]) > 0.17 and unit[i] @ unit[j] < -0.90
    ]
    if len(pairs) < 2:
        return None
    yy, xx = np.where((distance_transform_edt(mask) * cell > 0.65) & mask.astype(bool))
    if len(xx) < 30:
        return None
    stride = max(1, int(np.ceil(len(xx) / 1750)))
    yy, xx = yy[::stride], xx[::stride]
    xy = np.column_stack([xx, yy]) * cell
    h = z[yy, xx]
    dy, dx = np.gradient(gaussian_filter(z, 0.42 / cell), cell)
    normals = np.column_stack([dx[yy, xx], dy[yy, xx]])
    projected = xy @ slopes.T + planes[:, 2]
    tents = {pair: np.min(projected[:, pair], axis=1) for pair in pairs}
    single = min(float(np.minimum(abs(h - v), 1.5).mean()) for v in tents.values())
    best = None
    for a, b in combinations(pairs, 2):
        if set(a) & set(b) or abs(unit[a[0]] @ unit[b[0]]) > 0.74:
            continue
        candidates = (*a, *b)
        a_side = np.where(projected[:, a[0]] < projected[:, a[1]], *a)
        b_side = np.where(projected[:, b[0]] < projected[:, b[1]], *b)
        selected = np.where(tents[a] > tents[b], a_side, b_side)
        shares = np.array([(selected == i).mean() for i in candidates])
        if shares.min() < 0.022:
            continue
        err = abs(np.maximum(tents[a], tents[b]) - h)
        slope_error = np.linalg.norm(normals - slopes[selected], axis=1)
        confident = (err < 0.32) & (slope_error < 0.42)
        per_face = np.array([confident[selected == i].mean() for i in candidates])
        loss = float(np.minimum(err, 1.5).mean() + 0.45 * np.minimum(slope_error, 1.2).mean())
        if best is None or loss < best[0]:
            features = np.array(
                [
                    loss,
                    single - np.minimum(err, 1.5).mean(),
                    confident.mean(),
                    per_face.min(),
                    *np.quantile(err, [0.5, 0.75, 0.9]),
                    *np.quantile(slope_error, [0.5, 0.75, 0.9]),
                    *sorted(shares),
                    abs(unit[a[0]] @ unit[b[0]]),
                    np.min(pitch[list(candidates)]),
                ]
            )
            best = loss, planes[list(candidates)], features
    if best is None:
        return None
    _, p, features = best
    if features[1] < 0.06 or features[2] < 0.43 or features[3] < 0.2:
        return None
    ref, g = profile.ref, profile.g
    local = affinity.affine_transform(roof, [g, 0, 0, g, -ref[0] * g, -ref[1] * g])
    graph = envelope.drawing(local, p, [(0, 1), (2, 3)], ref, g)
    valleys = [q for q in graph["lines"] if q["kind"] == "valley"]
    ridges = [q for q in graph["lines"] if q["kind"] in ("ridge", "hip")]
    if (
        len(valleys) < 2
        or len(ridges) < 2
        or any(np.linalg.norm(np.diff(q["points"], axis=0)) * g < 0.65 for q in valleys)
    ):
        return None
    verified = []
    for q in valleys:
        p, dirs = profile.stations(q["points"])
        _, _, rise = profile.features(p, dirs)
        verified.append(float(np.mean(rise > 0.03)))
    x = np.r_[features, min(verified), np.mean(verified), len(valleys), len(graph["roofFaces"])]
    return graph, x
