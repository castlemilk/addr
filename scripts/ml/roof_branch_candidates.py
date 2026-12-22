"""Interior junctions observed in the image, in metres in the unshifted map frame."""

from dataclasses import dataclass

import cv2
import numpy as np
import shapely
from shapely.affinity import scale
from shapely.geometry.polygon import orient

from . import roof_shadow_evidence as edge
from .intersecting_pitch_evidence import corners, cross, units

norm = np.linalg.norm


@dataclass
class Context:
    rgb: np.ndarray
    detail: np.ndarray
    shape: object
    g: float
    offset: np.ndarray
    ring: np.ndarray
    sides: np.ndarray
    axes: np.ndarray
    segments: np.ndarray
    mixed: bool


def detect(rgb, poly, g, offset):
    """Seek both colour boundaries and faint cap lines. Work on native pixels."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    eq = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(6, 6)).apply(gray)
    arrays = []
    for z in (gray, eq):
        q = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, scale=0.88).detect(z)[0]
        if q is not None:
            arrays.append(q.reshape(-1, 2, 2))
    if not arrays:
        return np.empty((0, 2, 2))
    raw = (np.concatenate(arrays) - offset) * g
    n = norm(raw[:, 0] - raw[:, 1], axis=1)
    mid = raw.mean(1)
    ok = (n > 0.82) & shapely.contains_xy(poly.buffer(-0.17), *mid.T)
    s = raw[np.where(ok)[0][np.argsort(-n[ok], kind="stable")[:240]]]
    if not len(s):
        return s
    # Merge responses at the two scales when they describe the same position.
    sq = norm(s[:, None] - s[None], axis=3).max(2)
    rev = norm(s[:, None] - s[None, :, ::-1], axis=3).max(2)
    return s[~np.tril(np.minimum(sq, rev) < 0.24, -1).any(1)][:88]


def context(photo, roof, g, offset, mixed):
    if not roof.is_valid or roof.is_empty or roof.geom_type != "Polygon" or g <= 0:
        return
    poly = orient(scale(roof, xfact=g, yfact=g, origin=(0, 0)), sign=1.0)
    if len(poly.exterior.coords) > 68:
        return
    ring = np.asarray(poly.exterior.coords)[:-1]
    rgb = np.asarray(photo.convert("RGB"))
    segments = detect(rgb, poly, g, offset)
    if not len(segments):
        return
    shapely.prepare(poly)
    return Context(
        rgb,
        edge.enhanced(rgb),
        poly,
        g,
        offset,
        ring,
        np.roll(ring, -1, axis=0) - ring,
        edge.planes.frame(roof),
        segments,
        mixed,
    )


def to_edge(scene, p):
    """Forward distance to the first eave from the inferred junction."""
    a, b = p.transpose(1, 0, 2)
    u = units(b - a)
    rel = scene.ring - a[:, None]
    det = cross(u[:, None], scene.sides)
    ok = abs(det) > 1e-6
    safe = np.where(ok, det, 1)
    step = cross(rel, scene.sides) / safe
    where = cross(rel, u[:, None]) / safe
    return np.min(
        np.where(ok & (step > 0) & (where >= -1.0e-5) & (where <= 1.00001), step, np.inf), axis=1
    )


def compact(p, grid=0.21):
    ix = np.unique(np.rint(p.reshape(len(p), -1) / grid).astype("i4"), axis=0, return_index=True)[1]
    return p[np.sort(ix)]


def ridge_channels(scene, p):
    # An observed ridge can carry a subsidiary pitch. The ends of its
    # valleys can meet the eave or a shorter hipped end on the main plane.
    start, end = p.transpose(1, 0, 2)
    u = units(end - start)
    length = norm(end - start, axis=1)
    valid = (
        (length > 1.62)
        & (length < 12)
        & (abs(u @ scene.axes.T).max(1) > 0.958)
        & shapely.contains_xy(scene.shape.buffer(-0.85), *start.T)
    )
    if not valid.any():
        return []
    start = start[valid]
    end = end[valid]
    u = u[valid]
    length = length[valid]
    v = u[:, ::-1] * [-1, 1]
    arms = units(np.stack([u + v, u - v], axis=1))
    ends = start[:, None] + arms
    dist = to_edge(scene, np.stack([np.repeat(start, 2, axis=0), ends.reshape(-1, 2)], 1)).reshape(
        -1, 2
    )
    span = to_edge(scene, np.stack([start, end], 1))
    agree = (span < length + 1.65) & (span < length * 1.6)
    pairs = []
    for extent in (np.where(agree, span, length + 0.20), length * 0.69):
        tip = start
        rays = np.minimum(dist, 1.414 * extent[:, None])
        keep = (rays.min(1) > 1.13) & (rays.max(1) < 11.5) & (rays.min(1) > 0.53 * rays.max(1))
        if keep.any():
            pairs.append(
                np.concatenate([tip[:, None], tip[:, None] + rays[:, :, None] * arms], 1)[keep]
            )
    return pairs


def extensions(scene, p):
    # Rejoin the nearest nonparallel segment, including a gap in shadow.
    start, end = p.transpose(1, 0, 2)
    direction = units(end - start)
    seg = scene.segments
    normal = units(seg[:, 1] - seg[:, 0])
    det = cross(direction[:, None], normal)
    safe = np.where(abs(det) > 0.39, det, 1.0)
    delta = seg[:, 0] - end[:, None]
    d = cross(delta, normal) / safe
    pos = cross(delta, direction[:, None]) / safe
    span = norm(seg[:, 1] - seg[:, 0], axis=1)
    ok = (abs(det) > 0.39) & (d > 0.14) & (d < 1.92) & (pos > -0.36) & (pos < span + 0.36)
    gap = np.where(ok, d, np.inf).min(1)
    keep = np.isfinite(gap)
    if not keep.any():
        return []
    return [np.stack([start[keep], end[keep] + gap[keep, None] * direction[keep]], 1)]


def candidates(scene):
    """Fit two inclined planes against a third, even on a rectangular outline.
    Each physical intersection shares one apex. Single seams also compete
    independently when only one side is visible.
    """
    s = scene.segments
    a, b = s.transpose(1, 0, 2)
    v = units(b - a)
    i, j = np.where(np.triu(abs(v @ v.T) < 0.49, 1))
    parts = [s, s[:, ::-1]]
    bundles = []
    if len(i):
        diff = a[j] - a[i]
        det = cross(v[i], v[j])
        center = a[i] + (cross(diff, v[j]) / det)[:, None] * v[i]
        points = s[np.stack([i, j], 1)]
        distance = norm(points - center[:, None, None], axis=3)
        gap = distance.min(2)
        rad = distance.max(2)
        far = points[np.arange(len(i))[:, None], np.arange(2), distance.argmax(2)]
        eligible = (
            (gap.max(1) < 1.02)
            & (rad.min(1) > 1.16)
            & (rad.max(1) < 13.5)
            & (rad.min(1) > 0.44 * rad.max(1))
            & shapely.contains_xy(scene.shape.buffer(-0.34), *center.T)
        )
        if eligible.any():
            tip = center[eligible]
            outer = far[eligible]
            arms = units(outer - tip[:, None])
            spans = norm(outer - tip[:, None], axis=2)
            delta = to_edge(
                scene, np.stack([np.repeat(tip, 2, 0), outer.reshape(-1, 2)], 1)
            ).reshape(-1, 2)
            # Allow a slight extension through the final pixels of flashing.
            length = np.minimum(spans + 0.135, delta)
            bundles.append(
                np.concatenate([tip[:, None], tip[:, None] + length[:, :, None] * arms], 1)
            )
            symmetric = np.minimum(delta, spans.max(1)[:, None] + 0.16)
            bundles.append(
                np.concatenate([tip[:, None], tip[:, None] + symmetric[:, :, None] * arms], 1)
            )
            hit = (delta < spans + 1.34) & (delta < spans * 1.52)
            adjusted = np.where(hit, delta, length)
            if hit.any():
                bundles.append(
                    np.concatenate([tip[:, None], tip[:, None] + adjusted[:, :, None] * arms], 1)
                )
    # Test the projected roof axis as a symmetry hypothesis when the
    # second plane is partly hidden. A nearby observed segment must agree.
    p = np.concatenate(parts)
    start, end = p.transpose(1, 0, 2)
    ray = units(end - start)
    length = norm(end - start, axis=1)
    axis = scene.axes[np.argmax(ray @ scene.axes.T, axis=1)]
    other = 2 * (axis * ray).sum(1)[:, None] * axis - ray
    if len(p):
        for sign in [-1, 1]:
            d = other * sign
            matched = abs(d @ v.T)
            distance = np.minimum(
                norm(start[:, None] - a, axis=2), norm(start[:, None] - b, axis=2)
            )
            along = ((s.mean(1) - start[:, None]) * d[:, None]).sum(2)
            ok = (
                (abs((d * ray).sum(1)) < 0.38)
                & (length > 1.44)
                & (length < 10)
                & ((matched > 0.94) & (distance < 1.2) & (along > 0.27)).any(1)
            )
            if ok.any():
                t = start[ok]
                e = end[ok]
                q = t + d[ok] * length[ok, None]
                bundles.append(np.stack([t, e, q], 1))
    bundles.extend(ridge_channels(scene, p))
    pairs = np.empty((0, 3, 2))
    if bundles:
        pairs = np.concatenate(bundles)
        back = pairs[:, 1, 0] + 0.33 * pairs[:, 1, 1] > pairs[:, 2, 0] + 0.33 * pairs[:, 2, 1]
        pairs[back] = pairs[back][:, [0, 2, 1]]
        pairs = compact(pairs, 0.31)
        covered = shapely.covers(
            scene.shape.buffer(0.018), shapely.linestrings(pairs[:, [1, 0, 2]])
        )
        pairs = pairs[covered][:280]
    # Single arms start at measured intersections or the natural ends of
    # a visible segment. Stop at the eave for a near miss.
    dist = to_edge(scene, p)
    near = (dist < length + 1.2) & (dist > length * 0.70)
    ext = np.where(near, dist, length + 0.12)
    both = start - ray * 0.12
    segments = [p, np.stack([both, start + ray * ext[:, None]], 1)]
    segments.extend(extensions(scene, p))
    if len(pairs):
        segments.append(pairs[:, [[0, 1], [0, 2]]].reshape(-1, 2, 2))
    seg = np.concatenate(segments)
    covered = shapely.covers(scene.shape.buffer(0.018), shapely.linestrings(seg))
    seg = seg[covered & (norm(seg[:, 1] - seg[:, 0], axis=1) > 1.18)]
    if len(seg):
        back = seg[:, 1, 0] + 0.33 * seg[:, 1, 1] > seg[:, 0, 0] + 0.33 * seg[:, 0, 1]
        seg[back] = seg[back][:, ::-1]
        seg = compact(seg, 0.24)[:570]
    return pairs, seg


def pair_features(scene, p):
    rgb = scene.rgb
    x = edge.planes.features(
        rgb, p, scene.shape, corners(scene.shape), scene.segments, scene.g, scene.offset
    )
    t, left, r = p.transpose(1, 0, 2)
    mid = (left + r) / 2
    paths = np.concatenate([np.stack([t, y], axis=1) for y in [left, r, mid, t + 0.65 * (t - mid)]])
    strips = edge.strips(rgb, scene.detail, paths, scene.g, scene.offset)[
        :, [0, 3, 15, 18, 21, 24, 30, 34, 46, 49, 52, 55, 58, 64]
    ]
    a, b, c, d = np.split(strips, 4)
    return np.column_stack(
        [x, np.minimum(a, b), np.maximum(a, b), c, d, np.full(len(p), scene.mixed)]
    ).astype("f4")


def branch_features(scene, paths):
    """Evidence on the branch, at its contacts and beyond each endpoint."""
    rgb = scene.rgb
    a, b = paths.transpose(1, 0, 2)
    u = units(b - a)
    sizes = norm(b - a, axis=1)
    pts, axes, reflex, _ = corners(scene.shape)
    if not len(pts):
        return
    seg = scene.segments
    w = units(seg[:, 1] - seg[:, 0])
    span = norm(seg[:, 1] - seg[:, 0], axis=1)
    align = abs(u @ w.T)
    col = np.exp(-(1 - align) / 0.027)
    rel = seg[None] - a[:, None, None]
    lateral = abs(cross(rel, u[:, None, None])).mean(2)
    t = (rel * u[:, None, None]).sum(3) / sizes[:, None, None]
    lo, hi = t.min(2), t.max(2)
    overlap = np.clip(np.minimum(hi, 1) - np.maximum(lo, 0), 0, 1)
    near = np.exp(-lateral / 0.18) * col
    prem = near * overlap
    f = [
        sizes,
        abs(u @ scene.axes.T).max(1),
        prem.max(1),
        prem.sum(1),
        (near * np.maximum(hi - lo, 0)).max(1),
        np.full(len(paths), scene.mixed),
        np.full(len(paths), len(scene.ring)),
    ]
    rim = np.stack([scene.ring, scene.ring + scene.sides], axis=1)
    _, gap = edge.planes.base.first.nearest_rim(paths.reshape(-1, 2), rim)
    ends = []
    for i in (0, 1):
        start = paths[:, i]
        d = units(paths[:, 1 - i] - start)
        dist = norm(start[:, None] - pts[None], axis=2)
        side = norm(start[:, None, None] - seg, axis=3)
        nearest = side.min(2)
        weight = np.exp(-nearest / 0.38)
        dot = units(seg.mean(1)[None] - start[:, None]) * d[:, None]
        dot = dot.sum(2)
        out = weight * np.exp(-(1 + dot) / 0.07)
        normal = weight * np.exp(-abs(dot) / 0.22)
        corner_ang = (d @ axes.T) * np.exp(-dist / 0.56)
        active = weight * (1 - col)
        ends.append(
            np.column_stack(
                [
                    gap.reshape(-1, 2)[:, i],
                    dist.min(1, initial=12),
                    dist[:, reflex].min(1, initial=12),
                    corner_ang[:, reflex].max(1, initial=0),
                    corner_ang[:, ~reflex].max(1, initial=0),
                    active.max(1),
                    active.sum(1),
                    out.max(1),
                    (out * span).max(1),
                    normal.max(1),
                    (normal * span).max(1),
                    (weight * np.exp(-abs(dot - 0.7) / 0.1)).max(1),
                    (weight * np.exp(-abs(dot + 0.7) / 0.1)).max(1),
                ]
            )
        )
    optical = edge.strips(rgb, scene.detail, paths, scene.g, scene.offset)
    plus = edge.planes.statistics(rgb, paths, scene.g, scene.offset)
    return np.column_stack([*f, np.minimum(*ends), np.maximum(*ends), optical, plus[:, 5:]]).astype(
        "f4"
    )
