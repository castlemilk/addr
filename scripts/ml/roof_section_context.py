"""Test a proposed lower surface against its full perimeter and the approach outside it."""

import numpy as np
from shapely import Polygon

from . import roof_cover_appearance as appearance
from . import roof_eave_review as prior
from .roof_oblique_eaves import samples
from .roof_return_fit import frame


def evidence(p, rgb, g, z, proposals):
    """Wall and approach samples in the same frame as the proposal. No survey inputs."""
    if not proposals or z is None:
        return []
    colour = appearance.describe(rgb, appearance.frames([r["part"] for r in proposals]), g)
    return [describe(p, rgb, g, z, q, a) for q, a in zip(proposals, colour, strict=True)]


def cutback(rgb, z, g, corner, inward, across, level, limit):
    """Fit a short 45-degree return only when a *triangular area* loses height."""
    if limit < 1.15:
        return 0.0
    d = np.arange(0.25, limit + 0.55, 0.125)
    x, y = np.meshgrid(d, d)
    grid = corner + (x[..., None] * inward + y[..., None] * across) / g
    h = samples(z, grid)
    # Require both continuation directions. A uniformly displaced front or
    # one weak scan along a gutter should never clip a rectangular corner.
    away = (level - h) > 0.90
    # For a short return the height raster has only a couple of cells.
    # Require a coherent aerial edge and a fall on its outside, across most
    # of the diagonal. Test both ends independently. No forced symmetry.
    radii = np.arange(0.625, limit, 0.125)[:, None, None, None]
    t = np.linspace(0.14, 0.86, 13)[None, :, None, None]
    normal = (inward + across) / np.sqrt(2.0)
    pts = (
        corner
        + (
            radii * (t * inward + (1 - t) * across)
            + np.array([-0.34, -0.14, 0.14, 0.34])[None, None, :, None] * normal
        )
        / g
    )
    heights = samples(z, pts)
    colours = samples(rgb, pts).astype("f4")
    contrast = np.linalg.norm(colours[:, :, 2] - colours[:, :, 1], axis=-1)
    step = (level - heights[:, :, 0] > 0.82) & (abs(heights[:, :, 3] - level) < 0.62)
    supported = (step & (contrast > 18)).mean(1)
    score = np.median(contrast, 1) * supported
    if score.max() >= 20 and supported[score.argmax()] > 0.65 and away[0, 0]:
        return float(radii[score.argmax(), 0, 0, 0])
    if min(away[:3, :].mean(), away[:, :3].mean()) < 0.16 or not away[:3, :3].all():
        return 0.0
    total = x + y
    best = 0.0
    loss = away.sum()
    for radius in np.arange(1.0, limit, 0.125):
        outside = total < radius
        inside = (total >= radius + 0.25) & (total < radius + 0.85)
        cost = np.count_nonzero(away != outside)
        if (
            cost < loss
            and away[outside].mean() >= 0.80
            and np.mean(abs(h[inside] - level) < 0.70) >= 0.76
        ):
            best = float(radius)
            loss = cost
    if not best or loss > 0.45 * away.sum():
        return 0.0
    return best


def describe(p, rgb, g, z, q, appearance_row):
    a, u, v, span, (lo, hi, depth) = frame(p, q["edge"], q["part"], g)
    left, right = max(lo, 0), min(hi, span)
    t = np.linspace(0.08, 0.92, 21)
    contact = left + (right - left) * t
    along = lo + (hi - lo) * t
    # A shared wall needs a single drop onto the lower plane. A low strip
    # followed by another rise is evidence of daylight between buildings.
    join = a + (contact[:, None, None] * u + np.arange(-1.5, 1.51, 0.125)[None, :, None] * v) / g
    h = samples(z, join)
    core = (
        a + (along[:, None, None] * u + depth * np.linspace(0.18, 0.82, 11)[None, :, None] * v) / g
    )
    sub = samples(z, core)
    level = np.median(sub)
    trough = h[:, 9:].min(1)
    saddle = np.maximum(0, np.minimum(level, h[:, -2:].mean(1)) - trough)
    rise = np.max(h[:, 10:] - np.minimum.accumulate(h[:, 10:], axis=1), axis=1)
    offset = (np.argmax(h[:, :-4] - h[:, 4:], axis=1) - 10) * 0.125
    wall = h[:, :4].mean(1) - level
    under = (saddle > 0.50) | (rise > 0.70)
    single = (wall > 0.65) & (abs(offset) <= 0.50) & ~under
    # Test the complete outer eave and both exposed returns. The ends of
    # an offset garage can project beyond the original contact interval.
    rails = np.stack(
        [
            along[:, None] * u + depth * v,
            lo * u + depth * t[:, None] * v,
            hi * u + depth * t[:, None] * v,
        ]
    )
    normal = np.stack([v, -u, u])
    ds = np.arange(-1.25, 1.51, 0.125)
    grid = a + (rails[:, :, None] + normal[:, None, None] * ds[None, None, :, None]) / g
    rim = samples(z, grid)
    col = samples(rgb, grid).astype("f4")
    diff = rim[:, :, :-4] - rim[:, :, 4:]
    falls = diff.max(2)
    step = (diff.argmax(2) - 8) * 0.125
    # Local ratios preserve contrast through a broad cast shadow.
    near = col[:, :, 2:19]
    edge = np.linalg.norm(near[:, :, 2:] - near[:, :, :-2], axis=-1) / (
        20 + np.linalg.norm(near[:, :, 2:] + near[:, :, :-2], axis=-1)
    )
    visual = edge.mean(1)
    fit = (falls > 0.60) & (abs(step) <= 0.50) & (abs(rim[:, :, 3] - level) < 0.65)
    tall = level - rim[:, :, -3:].mean(2)
    # A garage approach should have a broad ground-level strip. Sample
    # outside all three faces, including doors on the side of an extension.
    ext = (
        a
        + (
            rails[:, :, None]
            + normal[:, None, None] * np.array([0.9, 1.3, 1.7, 2.15, 2.6, 3.1])[None, None, :, None]
        )
        / g
    )
    ground = samples(z, ext)
    surface = samples(rgb, ext).astype("f4")
    seen = np.minimum(ext, np.array(z.shape[::-1]) - 1 - ext).min(-1) >= 0
    lane = (level - ground > 1.65) & (level - ground < 4.7) & (np.ptp(surface, axis=-1) < 31) & seen
    pavement = lane & (surface.mean(-1) > 68) & (surface.mean(-1) < 222)
    paved = pavement.mean((1, 2))
    # One clear lane, not disconnected pavement beyond the roof. The door can
    # face either way, but the axis behind it must have space for a vehicle.
    apron = []
    for j, (face, length) in enumerate(((hi - lo, depth), (depth, hi - lo), (depth, hi - lo))):
        n = max(3, int(np.ceil(2.2 / (face * (t[1] - t[0])))))
        if n > len(t) or length < 4.45:
            apron.append(0.0)
            continue
        # Require support along the approach, with some tolerance for vehicles.
        clear = pavement[j] & (
            np.abs(ground[j] - np.median(ground[j], axis=1, keepdims=True)) < 0.50
        )
        strips = np.lib.stride_tricks.sliding_window_view(clear, n, axis=0).mean(2)
        apron.append(float((0.5 * strips.mean(1) + 0.5 * strips.min(1)).max()))
    back = samples(rgb, core).astype("f4")
    green = ((back[..., 1] - np.maximum(back[..., 0], back[..., 2])) > 7).mean()
    black = (back.mean(-1) < 45).mean()
    main_level = np.median(wall)
    end_match = abs(lo) < 0.35 and abs(hi - span) < 0.35
    grass = ((surface[..., 1] - np.maximum(surface[..., 0], surface[..., 2]) > 7) & seen).mean(
        (1, 2)
    )

    def tone(c):
        x = c.astype("f4").reshape(-1, 3)
        x = np.median(x[x.mean(1) >= np.percentile(x.mean(1), 40)], axis=0)
        return x / (x.sum() + 1)

    material = float(np.linalg.norm(tone(samples(rgb, join[:, :6])) - tone(samples(rgb, core))))
    support = fit.mean(1)
    photo = visual.max(1)
    step_height = float(np.median(tall[0]))
    flat = (abs(sub - level) < 0.36).mean()
    blocked = float(under.mean())
    short, long = sorted([depth, hi - lo])
    section = Polygon(q["part"])
    contact_fraction = (right - left) / (hi - lo)
    house_share = section.area / p.area
    added = Polygon(q["outline"]).difference(p)
    relative = added.area / section.area
    cuts = [0.0, 0.0]
    if end_match and min(support[1:]) < 0.66 and flat >= 0.88 and support[0] > 0.7:
        limit = min(2.65, 0.82 * depth, 0.35 * (hi - lo))
        box = np.array(q["part"])
        cuts = [
            cutback(rgb, z, g, box[1], u, -v, level, limit),
            cutback(rgb, z, g, box[2], -u, -v, level, limit),
        ]
    cues = [
        wall.mean(),
        wall.std(),
        np.median(wall),
        np.mean(abs(offset)),
        np.std(offset),
        saddle.mean(),
        np.percentile(saddle, 90),
        np.mean(rise),
        blocked,
        single.mean(),
        flat,
        np.std(sub),
        np.ptp(np.median(sub, 0)),
        np.ptp(np.median(sub, 1)),
        depth,
        hi - lo,
        short,
        long,
        short / long,
        house_share,
        relative,
        contact_fraction,
        right - left,
        (right - left) / span,
        min(abs(lo), abs(hi - span)),
        max(abs(lo), abs(hi - span)),
        material,
        step_height,
        float(support.min() * single.mean()),
        support.mean() * flat,
        support.min() * photo.min(),
        max(paved) * (short > 2.5) * (long > 4),
        max(grass) * short / long,
        max(apron),
        max(apron) * support[np.argmax(apron)],
        float(end_match),
        green,
        black,
    ]
    for array in [
        paved,
        grass,
        support,
        photo,
        np.abs(visual.argmax(1) - 7) * 0.125,
        np.median(tall, 1),
        tall.std(1),
        np.median(abs(step), 1),
        np.median(falls, 1),
        (tall > 1.6).mean(1),
        (abs(rim[:, :, 3] - level) < 0.36).mean(1),
    ]:
        cues.extend([array[0], min(array[1:]), max(array[1:])])
    if not np.isfinite(cues).all():
        raise ValueError("Invalid perimeter sample")
    return dict(
        cues=np.round(np.asarray(cues), 5).tolist(),
        appearance=appearance_row.tolist(),
        cuts=cuts,
        drive=float(max(paved)),
        apron=float(max(apron)),
        door=int(np.argmax(apron)),
        green=float(green),
        shadow=float(black),
        bothEnds=bool(end_match),
        rise=float(main_level),
        garden=float(max(grass)),
        gap=blocked,
        contact=float(single.mean()),
        flat=float(flat),
        step=step_height,
        sides=support.tolist(),
        edge=photo.tolist(),
        width=float(hi - lo),
        depth=float(depth),
        material=material,
        shared=float(right - left),
        extraCorners=int(prior.features(p, q, g)[-6]),
    )
