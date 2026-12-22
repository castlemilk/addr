"""Score a section and its returns using only the unmodified image, outline and scale."""

import numpy as np
from shapely import Polygon

from .roof_eave_layers import ccw, mag, sample, unit


def stats(pixel):
    light = pixel.mean(-1)
    z = np.log(pixel + 0.04)
    c = z - z.mean(-1, keepdims=True)
    return np.stack(
        [
            light.mean(-1),
            light.std(-1),
            (light < 0.16).mean(-1),
            light.min(-1),
            light.max(-1),
            np.abs(np.diff(light, axis=-1)).mean(-1),
            c[..., 0].mean(-1),
            c[..., 1].mean(-1),
            mag(np.diff(c, axis=-2)).mean(-1),
        ],
        axis=-1,
    )


def returns(rgb, g, items):
    # Width of contact, extent of the return, taper, contact fraction and compactness.
    features = []
    for z in items:
        a = z.arc
        u = unit(a[-1] - a[0])
        v = u[::-1] * [1, -1]
        w = mag(a[-1] - a[0]) * g
        dep = (a - a[0]) @ v * g
        span = (a - a[0]) @ u * g
        area = z.patch.area * g * g
        d = area / max(w, 1e-3)
        flanks = np.abs(np.array([unit(a[1] - a[0]), unit(a[-2] - a[-1])]) @ u)
        features.append(
            [
                w,
                d,
                area,
                d / w,
                dep.max(),
                np.ptp(span) / w,
                area / (z.patch.area + z.other.area) / g**2,
                area / (z.patch.length * g) ** 2,
                flanks.min(),
                flanks.max(),
                area / max(0.01, np.ptp(span) * dep.max()),
            ]
        )
    geom = np.asarray(features)
    line = np.asarray([[r.arc[0], r.arc[-1]] for r in items])
    u = unit(line[:, 1] - line[:, 0])
    v = u[:, ::-1] * [1, -1]
    start = line[:, 0]
    width = geom[:, 0]
    length = np.clip(geom[:, 1], 0.6, 10)
    # Look both inside and beyond each return, including where the seam itself is black.
    t = np.linspace(0.08, 0.92, 13)[None, :]
    across = np.column_stack(
        [
            np.tile([-0.65, -0.26], (len(items), 1)),
            width[:, None] * t,
            width[:, None] + [0.26, 0.65],
        ]
    )
    depth = np.column_stack(
        [
            np.tile([-1.2, -0.65, -0.28, 0, 0.28], (len(items), 1)),
            length[:, None] * t,
            length[:, None] + [0.24, 0.6],
        ]
    )
    grid = (
        start[:, None, None]
        + (
            across[:, :, None, None] * u[:, None, None]
            + depth[:, None, :, None] * v[:, None, None]
        )
        / g
    )
    px = sample(rgb, grid)
    band = px[:, 2:-2]
    lines = stats(band.transpose(0, 2, 1, 3))
    wing = band[:, :, 5:-2]
    face = stats(wing.reshape(len(items), -1, 3))
    near = stats(band[:, :, :3].reshape(len(items), -1, 3))
    end = stats(px[:, [0, 1, -1, -2], 5:-2])
    contact = mag(band[:, :, 2] - band[:, :, 4])
    edge = mag(band[:, :, -3] - band[:, :, -2])
    side = mag(px[:, [1, -2], 5:-2] - px[:, [2, -3], 5:-2]).mean(-1)
    phot = np.column_stack(
        [
            near,
            face,
            face - near,
            lines[:, 3],
            lines[:, 4],
            lines[:, -1],
            lines[:, 5:-2].std(1),
            end.min(1),
            end.max(1),
            contact.mean(1),
            contact.std(1),
            edge.mean(1),
            edge.std(1),
            side.min(1),
            side.max(1),
        ]
    )
    return geom, phot


def sections(rgb, g, items):
    geom, phot = returns(rgb, g, items)
    return np.column_stack([geom, phot]).astype("f4")


def corners(rgb, g, boxes):
    """Quadrants relative to both internal edges. No source coordinates in the features."""
    q = np.array(boxes)
    a = q[:, 0]
    u = q[:, 1] - a
    v = q[:, 3] - a
    size = np.column_stack([mag(u), mag(v)]) * g
    t = np.linspace(0.07, 0.93, 11)[None, :]

    def runs(d):
        return np.column_stack(
            [
                [-0.65, -0.26] / d[:, None],
                np.repeat(t, len(d), axis=0),
                1 + np.array([0.24, 0.52, 0.85]) / d[:, None],
            ]
        )

    x, y = map(runs, size.T)
    pix = sample(
        rgb,
        a[:, None, None]
        + u[:, None, None] * x[:, :, None, None]
        + v[:, None, None] * y[:, None, :, None],
    )

    def side(px):
        z = px[:, 2:-3]
        inn = stats(z[:, :, -3:].reshape(len(q), -1, 3))
        out = stats(z[:, :, :2].reshape(len(q), -1, 3))
        ec = mag(z[:, :, 1] - z[:, :, 3])
        new = mag(z[:, :, -5] - z[:, :, -3])
        return np.column_stack(
            [
                inn,
                out,
                inn - out,
                ec.mean(1),
                ec.std(1),
                new.mean(1),
                new.std(1),
                new.mean(1) - ec.mean(1),
            ]
        )

    vals = stats(pix[:, 2:-3, 2:-3].reshape(len(q), -1, 3))
    a1 = side(pix)
    b1 = side(pix.transpose(0, 2, 1, 3))
    core = stats(pix[:, -3:, -3:].reshape(len(q), -1, 3))
    return np.column_stack(
        [np.sort(size, axis=1), vals, core, core - vals, np.minimum(a1, b1), np.maximum(a1, b1)]
    ).astype("f4")


def inward(p, g):
    """Visible convex corners and missing returns on orthogonal roofs."""
    x = ccw(p.simplify(0.08 / g))
    for i, c in enumerate(x):
        d = x[i - 1] - c
        e = x[(i + 1) % len(x)] - c
        if abs(unit(d) @ unit(e)) > 0.12 or min(mag(d), mag(e)) * g < 0.65:
            continue
        yield c, d, e, d[0] * e[1] - d[1] * e[0] < 0


def recesses(p, guide, g):
    # For a square corner, the first unedited image contour must carry the
    # opposing inner vertex and meet both adjacent eaves again.
    if guide is None or not guide.is_valid or guide.interiors or p.interiors:
        return []
    vertices = np.array(guide.exterior.coords[:-1])
    results = []
    for c, d, e, convex in inward(p, g):
        if not convex or min(mag(d), mag(e)) * g < 4:
            continue
        if min(mag(vertices - c)) * g < 0.55:
            continue
        uv = np.stack([unit(d), unit(e)])
        coord = (vertices - c) @ np.linalg.inv(uv) * g
        for j, (x, y) in enumerate(coord):
            if not (0.65 < x < 3.6 and 0.65 < y < 3.6 and 1.0 < x * y < 6.5):
                continue
            if x > mag(d) * g * 0.5 or y > mag(e) * g * 0.5:
                continue
            nbr = coord[[(j - 1) % len(coord), (j + 1) % len(coord)]]
            if not any(
                abs(left[1]) < 0.22
                and abs(r[0]) < 0.22
                and abs(left[0] - x) < 0.72
                and abs(r[1] - y) < 0.72
                for left, r in [nbr, nbr[::-1]]
            ):
                continue
            box = np.array([c, c + uv[0] * x / g, vertices[j], c + uv[1] * y / g])
            cut = Polygon(box)
            if (
                not cut.is_valid
                or cut.difference(p).area * g * g > 0.005
                or cut.intersection(guide).area > 0.25 * cut.area
            ):
                continue
            xy = ccw(p)
            idx = np.argmin(mag(xy - c))
            if mag(xy[idx] - c) > 1e-5:
                continue
            q = Polygon(np.vstack([xy[:idx], box[1:], xy[idx + 1 :]]))
            if (
                not q.is_valid
                or q.difference(p).area * g * g > 0.005
                or abs((p.area - q.area - cut.area) * g * g) > 0.01
            ):
                continue
            if p.difference(guide).area > 3 * cut.area or guide.difference(p).area * g * g > 1:
                continue
            results.append((box, q))
    return results
