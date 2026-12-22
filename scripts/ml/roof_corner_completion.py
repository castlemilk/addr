"""Score a cut using the two eaves and both possible returns in the original RGB."""

import numpy as np
from shapely.geometry import Polygon

from .roof_association import in_frame, occluded_corners
from .roof_footprint_parts import parallel_runs
from .roof_level_support import mag, photo_features, sample
from .roof_missing_wings import Patch, unit


def line_features(lines, quad, g):
    """Compare continuity into each projected side with the two old edges."""
    stats = []
    for a, b in zip(quad, np.roll(quad, -1, axis=0), strict=True):
        axis = unit(b - a)
        length = mag(b - a) * g
        runs = parallel_runs(lines, a, axis, axis[::-1] * [1, -1], g)
        evidence = []
        for width in (0.33, 0.68):
            lo, hi, _ = runs[np.abs(runs[:, 2]) <= width].T
            support = (np.minimum(length, hi) - np.maximum(lo, 0)) / length
            evidence.append(float(support.max(initial=0)))
            across = []
            for start, end in ((lo, hi), (length - hi, length - lo)):
                across.append(np.minimum(-start / 1.25, end / length).clip(0, 1).max(initial=0))
            evidence.extend(sorted(across))
        stats.append(evidence)
    bars = np.array(stats)
    return np.hstack([np.sort(bars[:2], axis=0).ravel(), np.sort(bars[2:], axis=0).ravel()])


def grid_features(rgb, quads, g):
    # Compare material inside the L, the missing region and the background
    # beyond its eaves. Use normalised colour in addition to absolute contrast.
    a, tip, b, inner = quads.transpose(1, 0, 2)
    x, y = b - inner, a - inner
    t = np.linspace(0.09, 0.91, 11)

    def block(start, u, v):
        return sample(
            rgb,
            start[:, None, None]
            + u[:, None, None] * t[None, None, :, None]
            + v[:, None, None] * t[None, :, None, None],
        )

    patch = block(inner, x, y)
    side = 1.3 / g
    near = [block(inner, -unit(x) * side, y), block(inner, x, -unit(y) * side)]
    far = [block(b, unit(x) * side, y), block(a, x, unit(y) * side)]

    def green(z):
        light = z.mean(-1)
        excess = z[:, :, :, 1] - z[:, :, :, [0, 2]].mean(3)
        return ((excess > 0.045) & (excess > 0.12 * (light + 0.05))).mean((1, 2))

    # The vertex test proxies nearby vegetation, including grass.
    around = block(
        tip - 1 / g, np.broadcast_to([2 / g, 0], tip.shape), np.broadcast_to([0, 2 / g], tip.shape)
    )
    leaf = green(patch)
    corner = green(around)

    def norm(z):
        return z / (z.mean(-1, keepdims=True) + 0.08)

    def compare(z):
        vals = []
        for one, two in ((patch, z), (norm(patch), norm(z))):
            vals.extend(
                [
                    mag(one.mean((1, 2)) - two.mean((1, 2))),
                    mag(one.std((1, 2)) - two.std((1, 2))),
                    mag(one - two).mean((1, 2)),
                ]
            )
        vals.extend([green(z), z.mean((1, 2, 3)), z.mean(3).std((1, 2))])
        return np.column_stack(vals)

    def ordered(sides):
        v = [compare(z) for z in sides]
        return np.column_stack([np.minimum(*v), np.maximum(*v)])

    # Each patch is sampled in its own eave frame. No pixel coordinates, roof
    # identifiers, corner angle, cut dimensions or simulation flags enter X.
    return np.column_stack(
        [
            leaf,
            corner,
            patch.mean((1, 2, 3)),
            patch.mean(3).std((1, 2)),
            ordered(near),
            ordered(far),
        ]
    )


def describe(rgb, lines, g, quads):
    quads = np.asarray(quads)
    patches = [Patch("corner", v, None) for v in quads]
    x = np.column_stack(
        [
            grid_features(rgb, quads, g),
            np.stack([line_features(lines, q, g) for q in quads]),
            photo_features(rgb, g, patches),
            continuity_features(rgb, quads, g),
        ]
    ).astype("f4")
    if not np.isfinite(x).all():
        raise ValueError("Corrupt visual features")
    return x


def feasible(q, rgb, g):
    a, tip, b, inner = q
    return bool(
        in_frame(q, rgb)
        and abs(unit(a - tip) @ unit(b - tip)) < 0.17
        and mag(inner - (a + b - tip)) * g < 0.4
        and Polygon(q).is_valid
    )


def continuity_features(rgb, quads, g):
    """Look along each eave before, across and past the cut.

    Compare the roof-facing and background-facing strips on a common axis.
    Include colour-normalised distances to discount changes in illumination.
    """
    q = quads
    # two sides in the order baseline, cut, projected corner
    origin = q[:, [0, 2]]
    step = q[:, 1:2] - origin
    inward = unit(q[:, 3:4] - origin)
    t = np.linspace(0.08, 0.92, 12)[None, None, :, None]
    path = np.concatenate(
        [
            -unit(step)[:, :, None] * t * 1.8 / g,
            step[:, :, None] * t,
            step[:, :, None] + unit(step)[:, :, None] * t * 1.2 / g,
        ],
        axis=2,
    )
    d = np.arange(-8, 9) * 0.12 / g
    rgb_strip = sample(
        rgb, origin[:, :, None, None] + path[:, :, :, None] + inward[:, :, None, None] * d[:, None]
    )
    # Shape N x side x region x along x across x RGB
    pixels = rgb_strip.reshape(len(q), 2, 3, len(t[0, 0]), len(d), 3)
    profile = pixels.mean(3)
    change = profile[:, :, :, 4:] - profile[:, :, :, :-4]
    ref = change[:, :, 0]
    inside = pixels[:, :, :, :, -5:].mean((3, 4))
    outside = pixels[:, :, :, :, :5].mean((3, 4))
    dot = (change[:, :, 1] * ref).sum(-1)

    def compare(i, j):
        a, b = profile[:, :, i], profile[:, :, j]
        intensity = a - b
        normal = a / (0.08 + a.mean(-1, keepdims=True)) - b / (0.08 + b.mean(-1, keepdims=True))
        return [
            mag(inside[:, :, i] - inside[:, :, j]),
            mag(outside[:, :, i] - outside[:, :, j]),
            mag(intensity).mean(-1),
            mag(normal).mean(-1),
            mag(change[:, :, i] - change[:, :, j]).mean(-1),
        ]

    cols = [
        dot.max(-1),
        dot.mean(-1),
        mag(ref).max(-1),
        mag(change[:, :, 1]).max(-1),
        mag(change[:, :, 2]).max(-1),
        *compare(0, 1),
        *compare(1, 2),
    ]
    for view in [profile[:, :, 0], profile[:, :, 1]]:
        cols.extend([mag(view[:, :, j + 4] - view[:, :, j]) for j in (2, 4, 6, 8, 10)])
    # Paired returns count in either orientation.
    f = np.stack(cols, axis=-1)
    return np.column_stack([f.min(1), f.max(1)])


def panels(x):
    # Grid + line evidence, multiscale photo features, then 50 direction features.
    return {"surface": x, "eaves": np.column_stack([x[:, :64], x[:, 358:]])}


def permission(x):
    """Require some green near the corner, and honour photographed returns."""
    # 40 colour channels then four sorted groups of six line measurements.
    # Offsets 3, 9 in each pair are the wider of two alignment bands.
    inner = x[:, 52:64]
    return (x[:, :2].max(1) > 0.10) & (inner[:, 9] < 0.80) & (inner[:, 3] < 0.50)


def bands(x):
    """Separate a missing corner under foliage from an image-supported inset."""
    # The last 26 channels describe the wider ring, starting with its size,
    # aspect, mean line support and length-weighted line support.
    # Never loosen the check on a roof for which the wider photograph provides
    # too little context. Return support is taken over the wider search band.
    leafy = x[:, 0] >= 0.10
    hidden = leafy & (x[:, 1] >= 0.10) & (x[:, 61] < 0.20) & (x[:, -23] >= 0.20)
    return np.where(hidden, "hidden", np.where(leafy, "leafy", "visible"))


def decision(x, scores, limits):
    """Relax the score only where the tip is hidden and eaves anchor the fit."""
    group = bands(x)
    # structure() ends with the min and max of 11 per-side measurements.
    # Both axes need a visible run, or one must have majority support.
    # This rejects extensions over a lawn or into a courtyard when an
    # isolated green pixel group would otherwise unlock the lower threshold.
    both, best = x[:, -22], x[:, -11]
    anchored = (x[:, 1] >= 0.30) & ((both >= 0.20) | (best >= 0.55))
    route = np.where((group == "hidden") & ~anchored, "leafy", group)
    floor = np.array([limits[k] for k in route])
    return permission(x) & (scores >= floor), route


def combined(x, weights):
    from .roof_interior_valleys import logits

    return np.mean([logits(z, weights[key]) for key, z in panels(x).items()], axis=0)


def diagonal_features(rgb, lines, g, quads, rings):
    """Compare an apparent bevel with the missing triangular piece.

    The fourth point defines the sampling frame only. Use the actual diagonal
    for the veto and compare pixels on each side of it with those at both eaves.
    """
    from .roof_level_support import edge_support

    q = np.asarray(quads)
    a, b = q[:, 0], q[:, 2]
    u = np.linspace(0.10, 0.90, 19)[None, :, None]
    trace = a[:, None] + (b - a)[:, None] * u
    normal = unit(b - a)[:, ::-1] * [1, -1]
    # A fixed metric strip avoids learning the dimensions of a removed wedge.
    offsets = np.arange(-7, 8) * 0.12
    strip = sample(rgb, trace[:, :, None] + normal[:, None, None] * offsets[:, None] / g)
    contrasts = []
    for pixels in (strip, strip / (0.08 + strip.mean(-1, keepdims=True))):
        for k in (2, 4, 6):
            delta = pixels[:, :, 7 - k] - pixels[:, :, 7 + k]
            amp = mag(delta)
            contrasts.extend([mag(delta.mean(1)), amp.mean(1), amp.std(1), np.median(amp, 1)])
    evidence = []
    for ring, z in zip(rings, q, strict=True):
        left, _, right, _ = z
        path = np.stack([ring[-1], left, right, ring[1]])
        evidence.append(
            [edge_support(lines, path, g, tolerance_m=t)[1] for t in (0.28, 0.4 + 2 * g)]
        )
    return np.column_stack(
        [
            grid_features(rgb, q, g),
            np.stack([line_features(lines, z, g) for z in q]),
            continuity_features(rgb, q, g),
            *contrasts,
            [structure(ring, z, lines, g) for ring, z in zip(rings, q, strict=True)],
            evidence,
        ]
    ).astype("f4")


def triangle_frame(pts):
    a, tip, b = pts
    return np.stack([a, tip, b, a + b - tip])


def diagonal_band(x):
    # Fraction of the sloping segment backed by a line, including a
    # two-pixel alignment tolerance.
    return np.where(x[:, -1] < 0.20, "obscured", "diagonal")


def diagonal_permission(x):
    # A genuine photographed bevel vetoes even an attractive square.
    # Require greenery around the inferred corner and an observed anchor.
    return (
        (x[:, 1] >= 0.25)
        & (x[:, -2] < 0.35)
        & (x[:, -1] < 0.60)
        & (x[:, -25] >= 0.20)
        & (x[:, -13] >= 0.35)
    )


def outline_evidence(patch, rgb, g, lines):
    """Two geometric cases where a short local sample can be misleading.

    A shaved edge should be close to the long eave, with little support for
    the diagonal. A rectangular completion needs a photographed centre seam
    and two anchored eaves. Neither rule infers a roof level or edits a seam.
    """
    from .roof_association import _canopy_coverage
    from .roof_level_support import edge_support

    q, ring = patch.points, patch.ring
    a, tip, b = q[:3]
    reach = mag(q[[0, 2]] - tip) * g
    width = 0.4 + 2 * g
    if len(q) == 3:
        # A 45 degree chamfer may be intentional. Only consider shallow
        # departures (under 15 degrees) from a long, observed eave.
        if min(reach) > np.tan(np.deg2rad(15)) * max(reach):
            return
        if not in_frame(q, rgb) or abs(unit(a - tip) @ unit(b - tip)) > 0.12:
            return
        run = np.stack([ring[-1], a, b, ring[1]])
        s0, diagonal, s1, _ = edge_support(lines, run, g)
        anchor = (s0, s1)[int(reach.argmax())]
        if (
            anchor < 0.75
            or diagonal > 0.25
            or edge_support(lines, run, g, tolerance_m=width)[1] > 0.40
        ):
            return
        # Use only the tip measurement. The triangle is not an L cut.
        cover = _canopy_coverage(rgb, np.vstack([q, a + b - tip]), g)
        if not cover or cover[1] < 0.30:
            return
        return dict(source="shaved", tipCanopy=cover[1], support=anchor, diagonal=diagonal)
    if len(ring) != 4 or mag(ring[2] + tip - ring[1] - ring[3]) * g > 0.4:
        return
    s0, r0, r1, s1, _ = edge_support(
        lines, np.stack([ring[-1], a, q[3], b, ring[1]]), g, tolerance_m=width
    )
    if min(s0, s1) < 0.50 or max(r0, r1) >= 0.5 or min(r0, r1) >= 0.2:
        return
    cover = _canopy_coverage(rgb, q, g)
    # A ridge alone can run across a porch or separate roof. If most
    # of the proposed fill is visible, defer to the material classifier.
    if not cover or cover[0] < 0.50 or cover[1] < 0.30:
        return
    # The visible centre line should continue for most of the distance
    # between opposite eaves, close to halfway between the side edges.
    seams = []
    for i in (0, 1):
        axis = 0.5 * (ring[[i, (i + 1) % 4]] + ring[[(i + 3) % 4, (i + 2) % 4]])
        seams.append(edge_support(lines, axis, g, tolerance_m=width)[0])
    if max(seams) >= 0.65:
        return dict(
            source="centred", tipCanopy=cover[1], canopy=cover[0], seam=max(seams), anchors=[s0, s1]
        )


def score_bevels(patches, rgb, g, lines, weights, limits):
    """Return at most one inferred corner. Keep the full input ring untouched."""
    from .roof_interior_valleys import logits

    if not patches:
        return []
    frames = [triangle_frame(p.points) for p in patches]
    x = diagonal_features(rgb, lines, g, frames, [p.ring for p in patches])
    scores = logits(x, weights["diagonal"])
    route = diagonal_band(x)
    floor = np.asarray([limits[k] for k in route])
    take = np.flatnonzero(diagonal_permission(x) & (scores >= floor))
    if len(take) != 1:
        return []
    j = take[0]
    q = patches[j].points
    return [
        dict(
            status="projected",
            ring=q.tolist(),
            inferred=q[1].tolist(),
            area=Polygon(q).area * g * g,
            source="diagonal",
            band=route[j],
            score=float(scores[j]),
            tipCanopy=float(x[j, 1]),
            diagonal=float(x[j, -2]),
        )
    ]


def complete_corners(roof, rgb, g, model, lines=None):
    """Return existing and updated footprint proposals in the same image frame.

    Pass a frozen (weights, thresholds) pair. Keep all original review
    alternatives together, and never extend a second time from a projection.
    """
    from .roof_level_support import segments

    if (
        not np.isfinite(g)
        or g <= 0
        or roof.geom_type != "Polygon"
        or roof.is_empty
        or not roof.is_valid
        or roof.interiors
    ):
        return [], []
    if lines is None:
        lines = segments(rgb, g)
    prior = occluded_corners(roof, rgb, g, lines)
    if prior or not len(lines):
        return prior, prior
    return prior, rescue(roof, rgb, g, lines, *model)


def rescue(roof, rgb, g, lines, weights, limits):
    """Single-pass rescue of a rejected corner. Do not grow an inferred edge."""
    from .roof_missing_wings import proposals

    options = []
    context = []
    geometric = []
    bevels = []
    for patch in proposals(rgb, roof, g, corners_only=True):
        if len(patch.points) == 4 and not feasible(patch.points, rgb, g):
            continue
        a, tip, b = patch.points[:3]
        prev, end = patch.ring[-1], patch.ring[1]
        # Each original eave must be at least as long as the extrapolation.
        if (
            min(mag(prev - a) * g, mag(end - b) * g) < 2
            or mag(tip - a) > mag(prev - a)
            or mag(tip - b) > mag(end - b)
        ):
            continue
        info = outline_evidence(patch, rgb, g, lines)
        if info:
            geometric.append(
                dict(
                    status="projected",
                    ring=patch.points.tolist(),
                    inferred=tip.tolist(),
                    area=Polygon(patch.points).area * g * g,
                    **info,
                )
            )
        if len(patch.points) == 3:
            if feasible(triangle_frame(patch.points), rgb, g):
                bevels.append(patch)
            continue
        options.append(patch.points)
        context.append(structure(patch.ring, patch.points, lines, g))

    def fallback():
        if geometric:
            return geometric if len(geometric) == 1 else []
        return score_bevels(bevels, rgb, g, lines, weights, limits)

    if not options:
        return fallback()
    x = np.column_stack([describe(rgb, lines, g, options), context]).astype("f4")
    scores = combined(x, weights)
    accepted = []
    allowed, routes = decision(x, scores, limits)
    for q, features, score, ok, group in zip(options, x, scores, allowed, routes, strict=True):
        if not ok:
            continue
        accepted.append(
            dict(
                status="projected",
                ring=q.tolist(),
                inferred=q[1].tolist(),
                area=Polygon(q).area * g * g,
                score=float(score),
                band=group,
                canopy=float(features[0]),
                tipCanopy=float(features[1]),
                source="learned",
            )
        )
    # No chained inferences or arbitrary competition between multiple joins.
    if accepted:
        return accepted if len(accepted) == 1 else []
    return fallback()


def structure(ring, q, lines, g):
    """Context away from the missing corner. The projected tip is ring[0].

    Compare the adjacent eaves to parallel sections on the far side. Check
    whether the old notch repeats a step visible elsewhere on this roof.
    """
    from .roof_level_support import edge_support

    tip = ring[0]
    # Replace the projected spans with the visible ones when measuring
    # support. The rest of the outline does not depend on this projection.
    visible = np.vstack([q[2], ring[1:], q[0]])
    support = np.array(edge_support(lines, visible, g))[:-1]
    edges = np.diff(visible, axis=0)
    length = mag(edges) * g
    directions = unit(edges)
    relative = (ring - tip) * g
    axes = unit(np.stack([ring[-1] - tip, ring[1] - tip]))
    sides = relative @ axes.T
    span = np.maximum(1, np.ptp(sides, axis=0))
    area = Polygon(ring).area * g * g
    evidence = []
    for idx, k in enumerate((-1, 0)):
        axis = axes[idx]
        normal = axis[::-1] * [1, -1]
        aligned = abs(directions @ axis) > 0.985
        across = (visible - tip) @ normal * g
        middle = (across[1:] + across[:-1]) * 0.5
        far = aligned & (abs(middle) > 0.6)
        extent = length[k]
        mirrored = far & (abs(middle) > 0.8 * np.max(abs(across)))
        step = normal @ (q[3] - tip) * g
        aligned_step = far & (abs(middle - step) < 0.40)
        # A run in the return direction on the actual image, at a parallel
        # offset from the projected eave, is evidence of a real inset.
        cut = q[0 if idx == 0 else 2]
        runs = parallel_runs(lines, cut, axis, normal, g)
        near = runs[abs(runs[:, 2]) < 0.5]
        join = mag(cut - tip) * g
        over = near[(near[:, 0] < -0.4) & (near[:, 1] > 0.4)]
        crossing = np.minimum(-over[:, 0] / join, over[:, 1] / max(0.5, extent))
        match = abs(length - (extent + join)) < 0.45
        evidence.append(
            [
                support[k],
                float(extent >= join),
                np.max(support[mirrored], initial=0),
                np.max(support[far], initial=0),
                np.any(aligned_step),
                np.any(match & far),
                np.any(match & mirrored),
                np.any(abs(middle[far] - step) < 0.75),
                min(1.0, np.max(crossing, initial=0)),
                float((extent + join) >= 0.95 * span[idx]),
                min(1.0, length[far].sum() / span[idx]),
            ]
        )
    # Coarse bands avoid learning the survey coordinate precision or exact
    # equality between manufactured cuts.
    shape = np.round(np.clip(area / np.prod(span), 0, 1) * 10) / 10
    return [
        min(12, len(ring)),
        shape,
        np.mean(support),
        np.average(support, weights=length),
        *np.minimum(*evidence),
        *np.maximum(*evidence),
    ]
