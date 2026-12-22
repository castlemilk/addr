"""Apply a supported local recess without moving unrelated wings or merging levels."""

import cv2
import numpy as np
import shapely

from . import roof_connected_fit as fit
from .roof_connected_choices import structural
from .roof_connected_route import hazard
from .roof_extent_repairs import mask, parts


def tips(p):
    a = np.asarray(p.exterior.coords)[:-1]
    dist = np.roll(a, -1, 0) - a
    cross = np.roll(dist[:, 0], 1) * dist[:, 1] - np.roll(dist[:, 1], 1) * dist[:, 0]
    return a[cross < 0 if p.exterior.is_ccw else cross > 0]


def valid(p, q, g):
    return (
        not hazard(p, q, g)
        and q.area > 0.78 * p.area
        and q.minimum_clearance * g > 0.005
        and (q - p).area * g * g < 0.0001
    )


def agrees(learned, colour, mask_fit):
    # A vote that a pixel is part of a separate cover is still evidence of roof.
    return shapely.union_all([learned, colour, mask_fit], grid_size=1.0e-6)


def patch(p, g, d, choices, margin):
    # Two rays must have a visible direction and a shared return. Never turn a regular
    # eave into an opening just because of an internal seam or shaded patch.
    data = structural(p, g)
    if p.interiors or data[9] < 1 or d["axes"][3] < 0.52 or data[3] < 0.47:
        return p, "preserve"
    full = choices["learned"]
    # A competing building or a displaced crop needs registration before any local edit.
    if (full - p).area > 0.12 * p.area or (p - full).area > 0.20 * p.area:
        return p, "displaced"
    if len(full.exterior.coords) < 7 or full.equals(p):
        return p, "unresolved"
    points = tips(full)
    if not len(points):
        return p, "no return"
    outer = agrees(full, choices["colour"], choices["mask"])
    clip = outer.buffer(margin / g, join_style="mitre", mitre_limit=2)
    clip = shapely.union(clip, anchor_guard(p, d["matrix"], g), grid_size=1.0e-6)
    gone = shapely.difference(p, clip, grid_size=1.0e-6)
    if gone.area * g * g < 0.6:
        return p, "no agreement"
    a = d["matrix"]
    inside = d["field"][:, :, 5]
    strength = cv2.dilate(inside, np.ones((5, 5), np.uint8))
    z = np.rint(points @ a[:, :2].T + a[:, 2]).astype(int)
    ok = strength[z[:, 1].clip(0, 143), z[:, 0].clip(0, 143)] > 0.31
    corners = shapely.points(points[ok])
    keep = []
    cuts = []
    for part in parts(gone):
        close = np.any(shapely.distance(corners, part) * g < margin * 1.6 + 0.42)
        if not close or part.area * g * g < 0.60 or not bridge_evidence(p, part, a, g):
            keep.append(part)
            continue
        # Recess evidence comes from the full-cover map. A main-surface cut
        # could otherwise carve out the exact shape of a real patio.
        roi = mask(fit.m.warp(part, a), inside.shape) > 0
        values = d["field"][roi]
        if not len(values) or np.mean(values[:, 0] + values[:, 8]) > 0.43:
            keep.append(part)
            continue
        cuts.append(part)
    if not cuts:
        return p, "weak return"
    got = shapely.union_all(
        [shapely.intersection(p, clip, grid_size=1.0e-6), *keep], grid_size=1.0e-6
    )
    if valid(p, got, g):
        return got, "setback"
    return p, "topology"


def outlines(p, g, d, candidates, margin):
    q, status = select(p, g, d, candidates, margin)
    return dict(
        before=p,
        geometry=fit_geometry(p, d),
        native=candidates["learned"],
        colour=candidates["colour"],
        after=q,
    ), status


def fit_geometry(p, d):
    from .roof_connected_choices import geometric

    return geometric(p, (fit.m.warp(p, d["matrix"]), d["matrix"], d["axes"]), d["prior"])


def bridge_evidence(p, part, a, unit):
    """Limit a cut to the diagonal it explains. Preserve the far end of either adjoining eave."""
    xy = np.asarray(p.simplify(0.055 / unit).exterior.coords)[:-1]
    delta = np.roll(xy, -1, 0) - xy
    v = delta @ a[:, :2].T
    length = np.linalg.norm(delta, axis=1) * unit
    err = np.min(abs(v), axis=1) / np.maximum(1e-8, np.linalg.norm(v, axis=1))
    axial = err < 0.12
    # Vertex contact alone is not a shortcut. Measure the old oblique boundary actually replaced.
    segments = shapely.linestrings(np.stack([xy, np.roll(xy, -1, 0)], axis=1))
    touch = shapely.length(shapely.intersection(segments, part.buffer(0.065 / unit))) * unit
    if part.area * unit * unit < 0.45 * touch.sum() or touch[~axial].sum() < max(
        0.7, 0.45 * touch.sum()
    ):
        return False
    # A short segment can be a real return. A long straight segment can anchor a hidden tip.
    anchors = axial & (length >= 1.15)
    reliable = anchors | np.roll(anchors, 1)
    support = shapely.points(xy[reliable])
    if len(support) > 0 and np.any(shapely.contains(part.buffer(-0.12 / unit), support)):
        return False
    # An endpoint with supported incident sides must stay within the survey tolerance.
    on = shapely.distance(support, part) * unit < 0.025
    if on.any():
        left = shapely.difference(p, part, grid_size=1.0e-6)
        if left.is_empty or np.any(shapely.distance(support[on], left) * unit > 0.22):
            return False
    return True


def anchor_guard(p, a, g):
    """Keep the end of a straight run even if the next side vanishes under trees."""
    from shapely import box

    xy = np.asarray(p.simplify(0.055 / g).exterior.coords)[:-1]
    v = np.roll(xy, -1, 0) - xy
    lengths = np.linalg.norm(v, axis=1) * g
    z = v @ a[:, :2].T
    aligned = np.min(abs(z), axis=1) < 0.12 * np.linalg.norm(z, axis=1)
    stable = aligned & (lengths >= 1.15)
    if not stable.any():
        return shapely.Polygon()
    anchors = xy[stable | np.roll(stable, 1)] @ a[:, :2].T + a[:, 2]
    # Keep the fascia all the way through to its opposing side.
    half = np.linalg.norm(a[0, :2]) * 0.92 / g
    inv = cv2.invertAffineTransform(a)
    return shapely.union_all(
        [fit.m.warp(box(x - half, y - half, x + half, y + half), inv) for x, y in anchors]
    )


def complete_steps(p, g, d, choices):
    """Use supported runs as exact anchors when a single diagonal bridges a missing return."""
    if p.interiors or d["axes"][3] < 0.52:
        return p
    a = d["matrix"]
    v = np.asarray(p.exterior.coords)[:-1]
    delta = np.roll(v, -1, 0) - v
    length = np.linalg.norm(delta, axis=1)
    phi = np.arctan2(delta[:, 1], delta[:, 0])
    # Recover the roof basis without pulling it towards an oblique shortcut.
    valid_dir = (abs(np.angle(np.exp(4j * (phi - d["axes"][1])))) < 0.32) & (g * length > 0.75)
    if valid_dir.sum() < 3 or length[valid_dir].sum() < 0.45 * length.sum():
        return p
    angle = 0.25 * np.angle(np.sum(length[valid_dir] * np.exp(4j * phi[valid_dir])))
    c, s = np.cos(angle), np.sin(angle)
    basis = np.array([[c, -s], [s, c]])
    z = v @ basis
    u = np.roll(z, -1, 0) - z
    aligned = np.min(abs(u), axis=1) < 0.035 * length
    k = np.argmax(abs(u), axis=1)
    visible = choices["learned"]
    if (visible - p).area > 0.12 * p.area or (p - visible).area > 0.2 * p.area:
        return p
    target = tips(visible)
    if not len(target):
        return p
    indices = aligned & (length * g > 0.78)
    coords = []
    count = 0
    for i, point in enumerate(v):
        coords.append(point)
        j = (i + 1) % len(v)
        if (
            aligned[i]
            or not (indices[i - 1] and indices[j])
            or k[i - 1] == k[j]
            or min(abs(u[i])) * g < 0.6
        ):
            continue
        # Both adjacent runs must continue along the same direction, with no fold-back.
        if u[i - 1] @ u[i] <= 0 or u[j] @ u[i] <= 0:
            continue
        x = z[i].copy()
        x[k[j]] = z[j, k[j]]
        elbow = x @ basis.T
        triangle = shapely.Polygon([point, elbow, v[j]])
        if (
            not triangle.is_valid
            or triangle.area * g * g < 0.42
            or triangle.area > min(0.12 * p.area, 10.0 / (g * g))
        ):
            continue
        if (triangle - p).area > 1e-5:
            continue
        if np.linalg.norm(target - elbow, axis=1).min() * g > 0.58:
            continue
        local = fit.m.warp(triangle, a)
        roi = mask(local, d["prior"].shape) > 0
        fg = d["field"][roi]
        if not len(fg) or np.mean(fg[:, 0] + fg[:, 8]) > 0.41:
            continue
        if (triangle & choices["colour"]).area > 0.35 * triangle.area:
            continue
        coords.append(elbow)
        count += 1
    if not count:
        return p
    q = shapely.Polygon(coords).simplify(0.0001)
    return q if valid(p, q, g) else p


def select(p, g, d, choices, margin):
    # Keep each exact anchor wherever possible. A free fit is a separate review layer.
    q = complete_steps(p, g, d, choices)
    if q is not p:
        return q, "joined ends"
    return patch(p, g, d, choices, margin)
