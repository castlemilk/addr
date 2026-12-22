"""Locate complete photographed crests and connected surfaces fitted to independent laser heights."""

from collections import Counter

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from shapely import affinity
from shapely.geometry import Polygon

from . import measured_valley_branches as terrain
from . import roof_plane_envelope as envelope
from .roof_fold_evidence import evaluate_head


def crests(obs, frame, fold):
    """Segment bearings come from source pixels; extend them to the actual eaves."""
    gray = np.round(np.clip(obs.profile.photo * 255, 0, 255)).astype("uint8")
    raw = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if raw is None:
        return []
    pos = raw.reshape(-1, 2, 2) + obs.profile.origin
    uv = (pos - frame.origin) @ np.linalg.inv(frame.axes)
    delta = uv[:, 1] - uv[:, 0]
    lean = delta[:, 1] / np.where(abs(delta[:, 0]) > 1e-8, delta[:, 0], 1e-8)
    mid = uv[:, 0, 1] + (0.5 - uv[:, 0, 0]) * lean
    lo, hi = np.sort(uv[:, :, 0], axis=1).T
    overlap = np.maximum(0, np.minimum(hi, 0.96) - np.maximum(lo, 0.04))
    valid = (overlap > 0.09) & (mid > 0.20) & (mid < 0.80) & (abs(lean) < 0.38)
    if not valid.any():
        return []
    order = np.flatnonzero(valid)[np.argsort(-overlap[valid], kind="stable")]
    keep = []
    for i in order:
        if all(
            (abs(mid[i] - mid[j]) + 0.35 * abs(lean[i] - lean[j]))
            * np.linalg.norm(frame.axes[1])
            * obs.g
            > 0.18
            for j in keep
        ):
            keep.append(i)
        if len(keep) >= 32:
            break
    ix = np.asarray(keep)
    ends = np.stack(
        [
            np.column_stack((np.zeros(len(ix)), mid[ix] - 0.5 * lean[ix])),
            np.column_stack((np.ones(len(ix)), mid[ix] + 0.5 * lean[ix])),
        ],
        axis=1,
    )
    paths = frame.world(ends)
    score = evaluate_head(obs.matrix(paths), fold)
    gain = 0.70 * score[:, 0] + 0.38 * score[:, 3] + 0.32 * overlap[ix] - 0.30 * abs(mid[ix] - 0.5)
    return [
        (mid[ix[k]], lean[ix[k]], overlap[ix[k]], score[k, 0], score[k, 3], gain[k])
        for k in np.argsort(-gain, kind="stable")[:3]
    ]


def measured(obs):
    p = obs.profile
    if p.height is None:
        return []
    cell = p.cell
    valid = distance_transform_edt(p.mask) * cell > 0.60
    iy, ix = np.where(valid)
    if len(ix) < 22:
        return []
    xy = np.column_stack([ix, iy]) * cell
    z = p.height[iy, ix]
    smooth = gaussian_filter(p.height, 0.5 / cell)
    dy, dx = np.gradient(smooth, cell)
    slopes = np.column_stack([dx[iy, ix], dy[iy, ix]])
    pts = np.c_[xy, np.ones(len(xy))]
    patches = sorted(terrain.planes(p.height, p.mask, cell), key=lambda q: -q[2])
    dominant = []
    supports = []
    for beta, dist, count in patches:
        if count < max(7, len(ix) * 0.022):
            continue
        direct = dist[iy, ix] < 0.10
        if not direct.any():
            continue
        if any(
            np.linalg.norm(b[:2] - beta[:2]) < 0.11
            and abs(np.median((pts @ (b - beta))[direct])) < 0.45
            for b in dominant
        ):
            continue
        dominant.append(beta)
        supports.append(direct)
        if len(dominant) == 7:
            break
    if len(dominant) < 2:
        return []
    planes = np.asarray(dominant)
    values = pts @ planes.T
    roof = affinity.scale(
        affinity.translate(obs.roof, -p.ref[0], -p.ref[1]), xfact=obs.g, yfact=obs.g, origin=(0, 0)
    )
    candidates = {}
    for n in range(2, len(planes) + 1):
        local = values[:, :n]
        options = [(tuple(range(n)),)]
        for tol in (-0.10, 0.10):
            sets = []
            for i in range(n):
                supported = local[supports[i]]
                above = supported >= supported[:, i, None] + tol
                above[:, i] = True
                votes = Counter(tuple(np.where(v)[0]) for v in above)
                sets.append(votes.most_common(1)[0][0])
            # If a set contains another set, its minimum can never exceed that group's minimum.
            groups = tuple(sorted({q for q in sets if not any(set(m) < set(q) for m in sets)}))
            if groups and groups not in options:
                options.append(groups)
        for groups in options:
            family = "laser-wings" if len(groups) > 1 else "laser-pitches"
            controls = envelope.controlling(local, groups)
            used = np.unique(controls)
            if len(used) < 2:
                continue
            h = local[np.arange(len(z)), controls]
            err = abs(z - h)
            angle = np.linalg.norm(slopes - planes[controls, :2], axis=1)
            height_fit = (np.minimum(err, 1.2)).mean()
            slope_fit = np.minimum(angle, 0.9).mean()
            fractions = np.bincount(controls, minlength=n) / len(controls)
            small = (fractions[used] < 0.045).sum()
            cost = height_fit + 0.55 * slope_fit + 0.016 * len(used) + 0.02 * small
            stats = [
                np.mean(err < 0.20),
                np.mean(angle < 0.25),
                height_fit,
                slope_fit,
                cost,
                len(used),
                len(groups),
                np.min(fractions[used]),
                (np.quantile(z, 0.9) - np.quantile(z, 0.1)),
                np.max(fractions),
            ]
            if family not in candidates or cost < candidates[family][0]:
                candidates[family] = (cost, planes[:n], groups, stats)
    out = []
    for family, (_, planes, groups, stats) in candidates.items():
        graph = envelope.drawing(roof, planes, groups, p.ref, obs.g)
        if not graph["lines"] or len(graph["lines"]) > 32:
            continue
        faces = [Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]]
        if not all(f.is_valid for f in faces):
            continue
        out.append((family, graph, stats))
    return out
