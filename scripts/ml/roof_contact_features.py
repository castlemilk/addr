"""Evidence at a candidate's join and its three visible returns, in metres."""

import numpy as np
from shapely import Polygon

from .roof_section_choice import ranks


def appearance(chip):
    # Each aligned candidate spans rows and columns 5:27, including its join on row 5.
    # Exclude corners when looking for narrow gaps and material changes.
    v = chip.astype("float32") / 255
    inside = v[7:25, 7:25]
    t = inside.mean(2)
    colour = inside - t[:, :, None]
    sat = np.linalg.norm(colour, axis=-1)
    dx, dy = np.abs(np.diff(t, axis=1)), np.abs(np.diff(t, axis=0))
    features = [
        t.mean(),
        t.std(),
        np.mean(t < 0.19),
        np.mean(colour[:, :, 1] > 0.04),
        sat.mean(),
        sat.std(),
        dx.mean(),
        dy.mean(),
        np.std(t.mean(1)),
        np.std(t.mean(0)),
    ]
    edges = []
    for side in (v, v[::-1], v.transpose(1, 0, 2), v.transpose(1, 0, 2)[::-1]):
        pixels = side[:10, 7:25]
        grey = pixels.mean(2)
        across = np.diff(grey, axis=0)
        a = pixels[1:4].mean(0)
        b = pixels[7:10].mean(0)
        d = b - a
        edge = abs(across[2:7]).max(0)
        # A roof separated by a dark alley often has strong lines at *both* margins.
        channel = np.minimum(a.mean(1), b.mean(1)) - grey[3:7].min(0)
        edges.append(
            [
                edge.mean(),
                (edge > 0.12).mean(),
                np.mean(channel > 0.14),
                channel.mean(),
                np.linalg.norm(d.mean(0)),
                np.linalg.norm(d, axis=1).mean(),
                np.mean(a.mean(1) < 0.19),
                d.mean(),
                np.std(d.mean(1)),
                np.abs(across.mean(1)).max(),
            ]
        )
    near, far, left, right = np.array(edges)
    return np.concatenate((features, near, far, np.minimum(left, right), np.maximum(left, right)))


def row(p, q, a, x, j, g, chip, others):
    """No roof IDs, location, crop margins, survey levels or target labels."""
    rect = np.asarray(q[j])
    edge = rect[3] - rect[0]
    span = np.linalg.norm(edge) * g
    depth = np.linalg.norm(rect[1] - rect[0]) * g
    patch = Polygon(rect)
    u = edge * g / span
    v = u[::-1] * [1, -1]
    pts = (np.asarray(p.exterior.coords[:-1]) - rect[0]) * g
    along = pts @ u
    cross = pts @ v
    width = np.ptp(along)
    extent = np.ptp(cross)
    surface = p.area * g * g
    size = span * depth
    proximity = min([m.distance(patch) * g for m in others], default=12.0)
    rel = span / width
    infront = np.maximum(0, cross.max())
    extra = np.maximum(0, depth - infront)
    compact = surface / (width * extent)
    density = (surface + size) / (width * (extent + extra))
    inset = np.minimum(abs(along.min()), abs(along.max() - span))
    offset = abs(span * 0.5 - along.mean()) / width
    measurements = [
        size,
        span,
        depth,
        span / depth,
        rel,
        depth / extent,
        size / surface,
        compact,
        density,
        density - compact,
        inset,
        offset,
        infront,
        min(proximity, 12),
        span * span / surface,
        depth * depth / surface,
    ]
    score = ranks(a)
    other = np.arange(len(a)) != j
    # Compare against other sides, avoiding a large penalty for a small endpoint choice.
    corners = np.asarray(q)
    competing = other & (
        np.linalg.norm(corners.mean(1) - rect.mean(0), axis=1) * g > max(2, depth * 0.6)
    )
    d = a[j] - a[competing].max(0, initial=0)
    support = [
        score[j],
        score[j] - score[other].max(initial=0),
        score[j] - score[competing].max(initial=0),
        np.min(a[j]),
        np.max(a[j]),
        np.sqrt(a[j, 2] * a[j, 3]),
        a[j, 0] * a[j, 2],
    ]
    profile = x[j, [3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 17, 18, 21, 22]]
    return np.concatenate((a[j], d, support, measurements, profile, appearance(chip))).astype("f4")
