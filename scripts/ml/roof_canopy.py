"""Complete an occluded corner after the normal eave and surface checks abstain."""

import numpy as np

from .roof_corner_completion import grid_features, line_features, structure
from .roof_level_support import mag, sample
from .roof_missing_wings import unit


def greenery(rgb):
    light = rgb.mean(-1)
    return rgb[..., 1] - rgb[..., [0, 2]].mean(-1) > np.maximum(0.045, 0.12 * (light + 0.05))


def views(rgb, g, quads, rings):
    """Look across each long eave, its extrapolation and the competing short return.

    Measure foliage extending *into* the two adjacent roof strips. For the
    clear portion of an eave, follow the colour change on the roof side and
    the background side separately. Both sides use the same metric strips.
    """
    tip = quads[:, 1:2]
    ends = quads[:, [0, 2]]
    far = np.array([r[[-1, 1]] for r in rings])
    inward = unit(quads[:, 3:4] - ends)
    u = np.linspace(0.06, 0.94, 21)[None, None, :, None]

    def strip(start, end, normal):
        xy = start[:, :, None] + (end - start)[:, :, None] * u
        across = np.array([-0.92, -0.62, -0.34, -0.17, 0.17, 0.34, 0.62, 0.92]) / g
        return sample(rgb, xy[:, :, :, None] + normal[:, :, None, None] * across[:, None])

    long = strip(ends, far, inward)
    reach = strip(ends, tip, inward)
    old = strip(ends, quads[:, 3:4], unit(ends - tip))
    # Compare with a strip further into the retained roof.
    deep = strip(ends + inward * 1.5 / g, far + inward * 1.5 / g, inward)
    rows = []
    for block in (long, reach, old, deep):
        leaf = greenery(block)
        outer, inner = leaf[:, :, :, :4].mean(3), leaf[:, :, :, 4:].mean(3)
        rows.extend(
            [
                outer.mean(2),
                inner.mean(2),
                np.minimum(outer, inner).mean(2),
                abs(outer - inner).mean(2),
                np.mean((outer + inner) < 0.25, axis=2),
            ]
        )
        for colours in (block, block / (0.10 + block.mean(-1, keepdims=True))):
            delta = colours[:, :, :, 4:].mean(3) - colours[:, :, :, :4].mean(3)
            clear = ((inner + outer) < 0.25)[..., None]
            clean = (delta * clear).sum(2) / np.maximum(1, clear.sum(2))
            strength = mag(delta)
            rows.extend(
                [
                    mag(delta.mean(2)),
                    strength.mean(2),
                    strength.std(2),
                    mag(clean),
                    np.mean(strength > 0.12, 2),
                    mag(delta.mean(2)) / (strength.mean(2) + 0.02),
                ]
            )
    for bg in (slice(4), slice(4, None)):
        a = long[:, :, :, bg].mean(3)
        b = reach[:, :, :, bg].mean(3)
        c = deep[:, :, :, bg].mean(3)
        rows.extend(
            [
                mag(a.mean(2) - b.mean(2)),
                mag(a[:, :, :6].mean(2) - b[:, :, :6].mean(2)),
                mag(a.mean(2) - c.mean(2)),
                mag(a.std(2) - b.std(2)),
            ]
        )
    paired = np.stack(rows, axis=-1)
    return np.column_stack([paired.min(1), paired.max(1)])


def describe_canopy(rgb, g, lines, quads, rings):
    q = np.asarray(quads)
    x = np.column_stack(
        [
            grid_features(rgb, q, g),
            np.stack([line_features(lines, z, g) for z in q]),
            views(rgb, g, q, rings),
            [structure(r, z, lines, g) for r, z in zip(rings, q, strict=True)],
        ]
    ).astype("f4")
    if not np.isfinite(x).all():
        raise ValueError("Invalid eave samples")
    return x


def eligible(x, *, opposite=False):
    # Require greenery at the inferred corner and inside the gap. Strong
    # evidence along either short return blocks this extra pass.
    # Structure ends with the minimum and maximum over the two axes.
    # A single opposite eave cannot locate a corner. Require a majority
    # supported edge in each direction when relying on distant evidence.
    anchor = (x[:, -20] >= 0.5) if opposite else (x[:, -11] >= 0.25)
    return (x[:, 0] >= 0.35) & (x[:, 1] >= 0.25) & (x[:, 55] < 0.50) & (x[:, 61] < 0.80) & anchor


def predict(x, params):
    from .roof_interior_valleys import logits

    model, limits = params
    s = logits(x, model)
    direct = eligible(x) & (s >= limits["near"])
    mirrored = eligible(x, opposite=True) & (s >= limits["far"])
    return direct | mirrored, s


def canopy_corner(roof, rgb, g, lines, params):
    """One conservative extra pass. Do not use a new edge as its own anchor."""
    from shapely.geometry import Polygon

    from .roof_corner_completion import feasible
    from .roof_missing_wings import proposals

    if (
        not len(lines)
        or roof.geom_type != "Polygon"
        or roof.is_empty
        or roof.interiors
        or not roof.is_valid
    ):
        return []
    keep = []
    for patch in proposals(rgb, roof, g, corners_only=True):
        q = patch.points
        if len(q) != 4 or not feasible(q, rgb, g):
            continue
        ends = q[[0, 2]]
        runs = mag(patch.ring[[-1, 1]] - ends) * g
        if min(runs) < 2 or (mag(ends - q[1]) * g > runs).any():
            continue
        keep.append(patch)
    if not keep:
        return []
    x = describe_canopy(rgb, g, lines, [p.points for p in keep], [p.ring for p in keep])
    ok, s = predict(x, params)
    candidates = np.flatnonzero(ok)
    if len(candidates) != 1:
        return []
    i = candidates[0]
    q = keep[i].points
    return [
        dict(
            status="projected",
            source="canopy",
            ring=q.tolist(),
            inferred=q[1].tolist(),
            area=Polygon(q).area * g * g,
            score=float(s[i]),
            canopy=float(x[i, 0]),
            tipCanopy=float(x[i, 1]),
            anchor=float(x[i, -11]),
            opposite=float(x[i, -20]),
        )
    ]


def complete(roof, rgb, g, lines, model):
    from .roof_corner_completion import complete_corners

    prior, extra = model
    _, before = complete_corners(roof, rgb, g, prior, lines)
    if before or not np.isfinite(g) or g <= 0:
        return before, before
    return before, canopy_corner(roof, rgb, g, lines, extra) or interrupted_side(
        roof, rgb, g, lines
    )


def interrupted_side(roof, rgb, g, lines):
    """Bridge a broken canopy edge only when three other sides are visible.

    Change just the fragmented interval. A simple recess, isolated angled
    cut, short side or intact interior edge must not be squared by this pass.
    """
    from shapely import contains_xy
    from shapely.geometry import Polygon

    from .roof_association import in_frame
    from .roof_level_support import edge_support

    if (
        roof.geom_type != "Polygon"
        or roof.is_empty
        or not roof.is_valid
        or roof.interiors
        or len(roof.exterior.coords) < 11
        or not len(lines)
    ):
        return []
    with np.errstate(invalid="ignore"):
        frame = roof.minimum_rotated_rectangle
    if not frame.is_valid or roof.area < 0.60 * frame.area:
        return []
    corners = np.asarray(frame.exterior.coords[:-1])
    if not in_frame(corners, rgb):
        return []
    support = np.array(edge_support(lines, corners, g, tolerance_m=0.40 + 2 * g))
    k = int(support.argmin())
    if support[k] > 0.40 or np.min(np.delete(support, k)) < 0.65:
        return []
    start, end = corners[k], corners[(k + 1) % 4]
    span = mag(end - start)
    if span < mag(start - corners[k - 1]):
        return []
    a = np.array(roof.exterior.coords[:-1])
    if roof.exterior.is_ccw != frame.exterior.is_ccw:
        a = a[::-1]
    # Select a side run that reaches the tree, then continue its bearing.
    # The nearest vertex alone can leave a short sideways jog at the join.
    axis = unit(end - start)

    def continuation(corner, direction):
        adjacent = np.roll(a, direction, axis=0)
        along = a - adjacent
        distance = mag(corner - a)
        good = (
            (distance < 0.2 * span)
            & (mag(along) * g > 1.0)
            & (np.abs(along @ axis) < 0.2 * mag(along))
        )
        for i in np.argsort(distance):
            if not good[i]:
                continue
            coef = np.linalg.solve(np.stack([along[i], -axis], axis=1), corner - a[i])
            if 0 < coef[0] < 1 and abs(coef[1]) * g < 0.65:
                return int(i), a[i] + coef[0] * along[i]
        return None

    first = continuation(start, 1)
    last = continuation(end, -1)
    if not first or not last:
        return []
    left, start = first
    right, end = last
    path = np.roll(a, -left, axis=0)[: (right - left) % len(a) + 1]
    if len(path) < 8:
        return []
    # Avoid overwriting a coherent step or a long straight transition.
    lengths = mag(np.diff(path, axis=0))
    if lengths.max() > 0.38 * span or lengths.sum() > 1.65 * span:
        return []
    full = np.vstack([path, end, start])
    patch = Polygon(full)
    if (
        not patch.is_valid
        or patch.area * g * g < 1
        or patch.intersection(roof).area > 1e-6
        or roof.union(patch).geom_type != "Polygon"
        or roof.union(patch).interiors
    ):
        return []
    low, top = np.floor(full.min(0)).astype(int), np.ceil(full.max(0)).astype(int)
    yy, xx = np.mgrid[low[1] : top[1], low[0] : top[0]]
    mask = contains_xy(patch, xx, yy)
    if not mask.any():
        return []
    samples = rgb[yy[mask], xx[mask]].astype("f4") / 255
    vegetation = greenery(samples)
    dark = samples.mean(-1) < 0.23
    if vegetation.mean() < 0.12 or (vegetation | dark).mean() < 0.50:
        return []
    return [
        dict(
            source="interrupted",
            status="projected",
            ring=full.tolist(),
            inferred=start.tolist(),
            area=patch.area * g * g,
            canopy=float(vegetation.mean()),
            anchors=np.delete(support, k).tolist(),
            end=end.tolist(),
        )
    ]
