"""Constrained fitting of a simple or stepped roof from long, partially visible eaves."""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely import Polygon
from shapely.geometry.polygon import orient

from .roof_eave_pixels import norm, sample_grid


def axes(angle):
    x, y = np.cos(angle), np.sin(angle)
    return np.array([[x, y], [-y, x]])


def wrap(phi):
    return (phi + np.pi / 4) % (np.pi / 2) - np.pi / 4


def direction(v):
    return np.arctan2(v[..., 1], v[..., 0])


def bearing(p):
    coords = np.asarray(p.exterior.coords)
    d = np.diff(coords, axis=0)
    z = norm(d)
    return np.angle((np.exp(4j * direction(d)) * z**1.4).sum()) / 4


def boxfit(p, theta):
    basis = axes(theta)
    a = np.array(p.exterior.coords) @ basis.T
    (lft, top), (right, bottom) = a.min(0), a.max(0)
    return Polygon(np.array([[lft, top], [right, top], [right, bottom], [lft, bottom]]) @ basis)


def structure(p, g):
    # A deep return must survive even if its area is small.
    if not p.is_valid or p.area * g * g < 8:
        return None
    r = p.simplify(0.30 / g)
    theta = bearing(r)
    box = boxfit(p, theta)
    if p.area / box.area > 0.86 and p.hausdorff_distance(p.convex_hull) * g < 0.74:
        return orient(box)
    a = np.array(orient(r).exterior.coords)[:-1]
    # Remove a clipped bevel only when its neighbours run in perpendicular directions.
    for _ in range(4):
        d = np.roll(a, -1, axis=0) - a
        theta = bearing(Polygon(a))
        bad = abs(wrap(direction(d) - theta))
        if max(bad) < np.deg2rad(21):
            break
        i = int(np.argmax(bad))
        if len(a) < 5 or norm(d[i]) * g > 1.6:
            return None
        a = np.roll(a, -i, axis=0)
        m = (a[0] + a[1]) / 2
        a = np.vstack([m, a[2:]])
    if len(a) < 4 or len(a) % 2 or len(a) > 16:
        return None
    result = Polygon(a)
    if not result.is_valid:
        return None
    return result


def frame(shape):
    pts = np.asarray(shape.exterior.coords)
    d = np.diff(pts, axis=0)
    mid = pts[:-1] + d * 0.5
    lengths = norm(d)
    theta = bearing(shape)
    turns = np.rint((direction(d) - theta) / (np.pi / 2))
    if np.any(np.diff(np.r_[turns, turns[0]]) % 2 == 0):
        return None
    if np.any(abs(wrap(direction(d) - theta)) > np.deg2rad(23)):
        return None
    t = theta + turns * np.pi / 2
    tangent = np.column_stack([np.cos(t), np.sin(t)])
    normal = np.column_stack([tangent[:, 1], -tangent[:, 0]])
    return mid, lengths, normal, tangent


def reconstruct(mid, normals):
    d = (normals * mid).sum(1)
    pts = normals * d[:, None]
    return Polygon(pts + np.roll(pts, 1, axis=0))


@dataclass
class Fit:
    geometry: Polygon
    photo: Polygon
    strength: list
    rotation: float
    shifts: list
    samples: int
    occultation: list


def traces(rgb, g, points, ns, model, radius):
    offsets = np.arange(-radius, radius + 1, dtype="f4")
    scan = points[:, None] + ns[:, None] * offsets[None, :, None]
    n = np.repeat(ns, len(offsets), axis=0)
    responses = sample_grid(rgb, g, scan.reshape(-1, 2), n, model).reshape(len(points), -1)
    # Saturate strong isolated contrast. A branch should cost support, never create a new vertex.
    px = cv2.remap(
        rgb, scan.astype("f4"), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    ).astype("f4")
    r, y, b = px.transpose(2, 0, 1)
    tree = (y > r + 2) & (2 * y - r - b > 14) & (y > 20)
    interior = (offsets * g >= -1.34) & (offsets * g <= 0.2)
    obscured = tree[:, interior].mean(1) > 0.17
    noise = norm(np.diff(px, axis=1)).mean(1)
    reliability = np.where(obscured, 0.095, 1.0) * np.clip(60 / (noise + 1), 0.42, 1)
    step = max(1, round(0.21 / g))
    ix = np.arange(len(offsets))
    step_edge = norm(px[:, np.minimum(ix + step, len(ix) - 1)] - px[:, np.maximum(ix - step, 0)])
    support = 0.65 * responses + 0.35 * np.minimum(step_edge / 107, 1)
    return cv2.GaussianBlur(support, (5, 1), 0.78), reliability


def fit(p, rgb, g, model):
    if g <= 0 or not np.isfinite(g) or not np.isfinite(np.array(p.bounds)).all():
        raise ValueError("Bad eave metadata")
    shape = structure(p, g)
    data = frame(shape) if shape else None
    if not data:
        return None
    mid, L, n, t = data
    base = reconstruct(mid, n)
    if not base.is_valid or base.area < 0.75 * p.area or base.area > 1.30 * p.area:
        return None
    samples = [
        (0.5 - (np.arange(k) + 0.5) / k) * 0.9 * length
        for length in L
        for k in [int(np.clip(length * g / 0.39, 6, 38))]
    ]
    lines = np.concatenate(
        [
            u[:, None] * direction + centre
            for u, direction, centre in zip(samples, t, mid, strict=True)
        ]
    )
    sizes = list(map(len, samples))
    radius = int(np.ceil(1.65 / g))
    scores, reliability = traces(rgb, g, lines, np.repeat(n, sizes, axis=0), model, radius)
    rotations = np.radians(np.arange(-9.0, 9.1, 0.5))
    shifts = np.arange(-round(1.12 / g), round(1.12 / g) + 0.1, 0.5)
    heading = np.zeros_like(rotations)
    choices = []
    confidence = []
    parts = np.cumsum(sizes)[:-1]
    rejected = []
    for u, w, weight, length in zip(
        samples, np.split(scores, parts), np.split(reliability, parts), L, strict=True
    ):
        rejected.append(float((weight < 0.2).mean()))
        x = radius + shifts[None, :, None] - np.tan(rotations[:, None, None]) * u[None, None, :]
        valid = (x >= 0) & (x < 2 * radius)
        j = np.clip(np.floor(x).astype(int), 0, 2 * radius - 1)
        y = np.arange(len(u))
        prob = np.where(valid, w[y, j] + (w[y, j + 1] - w[y, j]) * (x - j), 0.10)
        # Bounded votes with a weak displacement prior. The direction is shared by all sides.
        support = (np.clip(prob, 0.12, 0.95) * weight).sum(-1) / max(
            weight.sum(), len(weight) * 0.42
        )
        prior = 0.06 * (shifts * g) ** 2 * max(1, 3 / (length * g))
        merit = support - prior
        pick = np.argmax(merit, axis=1)
        choices.append(shifts[pick])
        confidence.append(support[np.arange(len(rotations)), pick])
        heading += np.minimum(length * g, 17) * merit.max(1)
    index = np.argmax(
        heading / np.minimum(L * g, 17).sum() - 0.023 * (np.degrees(rotations) / 7.0) ** 2
    )
    angle = rotations[index]
    offset = np.array(choices)[:, index]
    strength = np.array(confidence)[:, index]
    # Very short returns use the common orientation but have too little evidence to move.
    offset[(strength < 0.36) | (L * g < 1.6)] = 0
    proposal = reconstruct(mid + n * offset[:, None], n @ axes(angle))
    if (
        not proposal.is_valid
        or proposal.area < 0.72 * p.area
        or proposal.area > 1.34 * p.area
        or base.hausdorff_distance(proposal) * g > 2.2
    ):
        return None
    if p.interiors:

        def keep_openings(shape):
            candidate = Polygon(shape.exterior, p.interiors)
            return (
                candidate
                if candidate.is_valid
                else shape.difference(Polygon(p.exterior).difference(p))
            )

        proposal = keep_openings(proposal)
        base = keep_openings(base)
        if any(
            v.geom_type != "Polygon"
            or not v.is_valid
            or any(
                v.intersection(Polygon(h)).area > 1e-7
                or (Polygon(h).area >= 1 and not Polygon(v.exterior).contains(Polygon(h)))
                for h in p.interiors
            )
            for v in [proposal, base]
        ):
            return None
    return Fit(
        base,
        proposal,
        strength.tolist(),
        float(np.degrees(angle)),
        (offset * g).tolist(),
        len(lines),
        rejected,
    )
