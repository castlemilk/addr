"""Estimate exposed eaves at native resolution. Distinguish crop motion from a real return."""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely import Polygon
from shapely.geometry.polygon import orient

from .roof_extent_repairs import mask

PITCH = 0.10
GRID = np.arange(-45, 46) * PITCH
INDEX = np.arange(9, 82)
DELTA = GRID[INDEX]


# Hard evidence for absolute endpoints comes from adjoining sides, not a bounding rectangle.
@dataclass
class Evidence:
    rgb: np.ndarray
    signals: np.ndarray
    match: float
    roof: np.ndarray


def evidence(image, p, predictions):
    """Associate one full roof and keep competing detections, patio and foliage distinct."""
    if p.is_empty or not p.is_valid or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Invalid frame")
    loc = mask(p, image.shape).astype(bool)
    null = np.zeros(image.shape[:2], np.float32)
    chosen = other = patio = tree = null
    iou = 0.0
    if predictions is not None:
        for j in range(3):
            probs = predictions["p" + str(j)]
            conf = predictions["s" + str(j)]
            if probs.shape != (len(conf), *loc.shape):
                raise ValueError("Wrong segmentation frame")
            if not len(conf):
                continue
            if j == 0:
                binary = probs >= 128
                inter = binary[:, loc].sum(1)
                overlap = inter / np.maximum(1, binary.sum((1, 2)) + loc.sum() - inter)
                index = np.argmax(overlap * np.clip(0.72 + 0.28 * conf, 0, 1))
                iou = float(overlap[index])
                if iou > 0.12:
                    chosen = probs[index].astype("f") / 255
                    candidates = (overlap < 0.18) & (conf > 0.32)
                    if candidates.any():
                        other = probs[candidates].max(0).astype("f") / 255
            else:
                ok = conf > (0.24 if j == 1 else 0.44)
                if not ok.any():
                    continue
                field = (probs[ok].astype("f") * conf[ok, None, None]).max(0) / 255
                if j == 1:
                    patio = field
                else:
                    tree = field
    rgb = image.astype("f") / 255.0
    return Evidence(image, np.dstack((rgb, chosen, other, patio, tree)), iou, chosen)


def spans(p):
    """Start and end corners, tangent, outward normal and length in pixels."""
    v = np.array(orient(p, 1).exterior.coords)
    span = np.diff(v, axis=0)
    norm = np.linalg.norm(span, axis=1)
    tangent = span / norm.clip(0.00001)[:, None]
    return v[:-1], tangent, tangent[:, ::-1] * [1, -1], norm


def sample(image, pts):
    xy = pts.astype("f").reshape(-1, pts.shape[-2], 2)
    return cv2.remap(image, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(
        (*pts.shape[:-1], image.shape[-1])
    )


def features(e, p, g, jitter=None):
    """Pool parallel transects by whole line and by corner, retaining both continuation tests."""
    a, t, n, length = spans(p)
    if g <= 0 or not np.isfinite(g):
        raise ValueError("Invalid scale")
    start = np.zeros(len(a)) if jitter is None else jitter
    along = np.linspace(0.05, 0.95, 16)[None, :] * length[:, None]
    probes = np.column_stack([along, np.full(len(a), -0.42 / g), length + 0.42 / g])
    base = a[:, None, :] + t[:, None, :] * probes[:, :, None]
    off = (GRID[None, :] + start[:, None]) / g
    pts = base[:, None, :, :] + off[:, :, None, None] * n[:, None, None, :]
    data = sample(e.signals, pts)
    # Sample at fixed physical distances. The candidate's unknown displacement is not an input.
    x = data[:, INDEX]
    rgb = x[..., :3]
    visual = []
    semantic = []

    def pool(dest, ar):
        section = ar[:, :, :16]
        ends = np.stack((section[:, :, :4].mean(2), section[:, :, -4:].mean(2)), 2)
        dest.extend([section.mean(2), section.std(2), ends.min(2), ends.max(2)])

    channels = []
    for radius in (2, 5, 8):
        inside = data[:, INDEX - radius]
        outside = data[:, INDEX + radius]
        diff = inside - outside
        colour = np.linalg.norm(diff[..., :3], axis=-1)
        pool(visual, colour)
        pool(visual, diff[..., :3].mean(-1))
        if radius != 8:
            for arr in (inside, outside):
                pix = arr[:, :, :16, :3]
                visual.extend(
                    [
                        pix.mean((2, 3)),
                        pix.std(2).mean(2),
                        (pix[..., 1] - pix[..., [0, 2]].mean(-1)).mean(2),
                    ]
                )
            # Contrast across each short return, measured beyond both ends of this line.
            for arr in (inside, outside):
                contrast = np.linalg.norm(arr[:, :, [1, 14], :3] - arr[:, :, 16:, :3], axis=-1)
                visual.extend([contrast.min(2), contrast.max(2)])
        if radius == 2:
            channels.append(colour[:, :, :16].mean(2))
        for k in range(3, 7):
            if k == 3 or radius == 5:
                pool(semantic, diff[..., k])
                semantic.extend([inside[:, :, :16, k].mean(2), outside[:, :, :16, k].mean(2)])
        if radius == 5:
            # Neighbour on one side and open sky on the other are different endpoint conditions.
            for arr in (inside, outside):
                edge = arr[:, :, [1, 14], 3] - arr[:, :, 16:, 3]
                semantic.extend([edge.min(2), edge.max(2)])
    pool(visual, rgb.mean(-1))
    vis = np.stack(visual, axis=2)
    combined = np.concatenate((vis, np.stack(semantic, axis=2)), axis=2)
    return vis, combined, channels[0]


def likelihood(classifier, x):
    return classifier.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1].reshape(x.shape[:2])


def locators(scores, normals, span_m):
    """Vote on a shared image translation without using the side currently being assessed."""
    offsets = np.arange(-1.8, 1.81, 0.10)
    mesh = np.stack(np.meshgrid(offsets, offsets), -1).reshape(-1, 2)
    shifts = normals @ mesh.T
    idx = np.rint((shifts - DELTA[0]) / PITCH).astype(int)
    sm = cv2.GaussianBlur(scores.astype("f"), (11, 1), 1.9)
    votes = np.take_along_axis(sm, idx, axis=1)
    length = np.minimum(span_m, 9.0) * (span_m >= 1.3)
    votes *= length[:, None]
    # Require at least two independent directions. All movement estimates are in the image only.
    constraint = np.abs(normals @ normals.T) < 0.52
    overall = votes.sum(0)
    readings = []
    for i in range(len(span_m)):
        live = np.arange(len(span_m)) != i
        total = length[live].sum()
        field = (overall - votes[i]) / max(1.0, total) - 0.018 * np.linalg.norm(mesh, axis=1)
        best = np.argmax(field)
        seen = live & (votes[:, best] > 0.25 * length) & (length > 0)
        if seen.sum() >= 3 and constraint[seen][:, seen].any():
            readings.append(mesh[best])
        else:
            readings.append(np.zeros(2))
    return np.array(readings)


def adjust(points, i, amount, normals, tangents, g):
    """Intersect the displaced eave with the unchanged neighbours, refusing a reversed step."""
    j = (i + 1) % len(points)
    moved = points.copy()
    for k, s in ((i, i - 1), (j, j)):
        projection = np.dot(tangents[s], normals[i])
        if abs(projection) < 0.85:
            return
        moved[k] += tangents[s] * (amount / g / projection)
    dv = np.roll(moved, -1, 0) - moved
    if (np.sum(dv * tangents, axis=1) * g < 0.22).any():
        return
    q = Polygon(moved)
    if q.is_valid and not q.is_empty:
        return q


def actions(p, g, score):
    """Allow at most one side shift between two anchored perpendicular runs."""
    a, t, n, span = spans(p)
    if len(a) < 6 or p.interiors:
        return []
    if np.min(np.abs(np.sum(n * np.roll(t, 1, 0), axis=1))) < 0.925:
        return []
    motion = locators(score, n, span * g)
    result = []
    for i, s in enumerate(score):
        if span[i] * g < 1.4:
            continue
        centre = np.dot(n[i], motion[i])
        # An intact visible eave at the aligned position wins a tie.
        delta = DELTA - centre
        here = float(s[abs(delta) <= 0.24].max())
        possible = np.where(
            (abs(delta) > 0.27) & (abs(delta) <= 1.9), s - 0.055 * abs(delta), -10
        )
        peak = int(np.argmax(possible))
        if possible[peak] <= here:
            continue
        zone = abs(DELTA - DELTA[peak]) <= 0.20
        amount = float(np.average(delta[zone], weights=s[zone] ** 2 + 1.0e-6))
        if abs(amount) < 0.27:
            continue
        q = adjust(a, i, amount, n, t, g)
        if q is None or (q ^ p).area / p.area > 0.115:
            continue
        # Return ends must still be supported in the common image frame.
        adjacent = []
        for side in (i - 1, (i + 1) % len(a)):
            projected = motion[i] @ n[side]
            adjacent.append(float(score[side, abs(DELTA - projected) <= 0.36].max()))
        evidence = float(possible[peak] - here) * (0.55 + 0.45 * min(adjacent))
        result.append(
            (
                evidence,
                q,
                dict(
                    index=i,
                    move=amount,
                    old=here,
                    new=float(s[peak]),
                    offset=motion[i].tolist(),
                    supports=adjacent,
                ),
            )
        )
    return sorted(result, key=lambda x: -x[0])
