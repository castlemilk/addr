"""Independent measurements of the seam, the eave and each exposed return."""

import numpy as np

from .roof_oblique_eaves import samples


def supported(x):
    """Broad search. A partially shaded return may be supported by the other end."""
    return (
        (x[:, 2] >= 0.35)
        & (x[:, 60] <= 0.32)
        & (x[:, 65] < 0.52)
        & (x[:, 66] > 0.8)
        & (x[:, 17] >= 0.24)
        & (x[:, 47] >= 0.24)
    )


def measurements(rgb, z, g, bank, indices, x):
    if not len(indices):
        return np.empty((0, 0), "f4")
    rows = [bank[j] for j in indices]
    parts = [np.asarray(r["ring"]) for r in rows]
    a, end = np.array([(q[0], q[-1]) for q in parts]).transpose(1, 0, 2)
    distance = np.linalg.norm(end - a, axis=1)
    u = (end - a) / distance[:, None]
    v = u[:, ::-1] * [1, -1]
    width = distance * g
    t = np.linspace(0.08, 0.92, 13)
    d0 = []
    d1 = []
    cut = []
    lo = []
    hi = []
    for i, (q, r) in enumerate(zip(parts, rows, strict=True)):
        s = (q - a[i]) @ u[i] * g
        h = (q - a[i]) @ v[i] * g
        lo.append(s.min())
        hi.append(s.max())
        step = r["source"] == "step"
        cut.append(s[2] if step else width[i] / 2)
        d0.append(h[1] if step else h.max())
        d1.append(h[-2] if step else h.max())
    lo, hi, d0, d1, cut = [np.array(y)[:, None] for y in (lo, hi, d0, d1, cut)]

    def pos(s, h):
        return a[:, None, :] + (s[..., None] * u[:, None, :] + h[..., None] * v[:, None, :]) / g

    s = lo + (hi - lo) * t
    h = np.where(s < cut, d0, d1)
    seam = pos(width[:, None] * t, np.zeros_like(h))
    rails = np.stack((seam, pos(s, h), pos(lo, d0 * t), pos(hi, d1 * t)), 1)
    normals = np.stack((v, v, -u, u), axis=1)
    offsets = np.arange(-1.5, 1.501, 0.15)
    xy = rails[:, :, :, None] + normals[:, :, None, None] * offsets[None, None, None, :, None] / g
    heights = samples(z, xy)
    c = samples(rgb, xy).astype("f4")
    bright = c.mean(-1)
    # Use relative colour edges and chromaticity. A drop in illumination alone
    # need not be a wall, and a bright rim can obscure its true position.
    chroma = (c + 4) / (c.sum(-1, keepdims=True) + 12)
    edge = np.linalg.norm(chroma[..., 2:, :] - chroma[..., :-2, :], axis=-1)
    val = (bright[..., 2:] - bright[..., :-2]) / (bright[..., 2:] + bright[..., :-2] + 16)
    edge_strength = np.abs(val) + edge * 1.8
    height_edge = heights[..., :-4] - heights[..., 4:]
    drop = heights[..., :5].mean(-1) - heights[..., -5:].mean(-1)
    peak = height_edge.max(-1)
    loc = (height_edge.argmax(-1) - 8) * 0.15
    line = np.max(edge_strength[..., 5:14], axis=-1)
    distance = (edge_strength.argmax(-1) - 9) * 0.15
    coincidence = (abs(distance - loc) < 0.46) & (peak > 0.42) & (line > 0.12)
    clear = (drop > 1.15) & (np.abs(loc) < 0.76)
    lip = bright[..., 5:14].max(-1) - np.maximum(
        bright[..., :4].mean(-1), bright[..., -4:].mean(-1)
    )
    # Aggregate weaker and stronger returns separately. The far eave and
    # wall require directional information, so do not interchange those.
    values = []

    def add(*args):
        values.extend(args)

    def pool(*args):
        for y in args:
            add(y[:, 0], y[:, 1], y[:, 2:].min(1), y[:, 2:].max(1))

    pool(
        clear.mean(-1),
        coincidence.mean(-1),
        line.mean(-1),
        line.std(-1),
        (lip > 22).mean(-1),
        np.median(loc, axis=-1),
        loc.std(-1),
        drop.std(-1),
        (abs(drop) < 0.45).mean(-1),
        np.mean(heights[..., 6:15].max(-1) - heights[..., :4].mean(-1), axis=-1),
    )
    # The correct return should keep dropping outside the patch. Check
    # whether its ends merely sit on the same larger terrace.
    good = clear[:, 1:]
    add(
        good.mean((1, 2)),
        good.mean(2).min(1),
        (good[:, 0] & clear[:, 0]).mean(1),
        good[:, :, 2:11].all(1).mean(1),
        clear[:, 0, :3].mean(1) + clear[:, 0, -3:].mean(1),
    )
    inner_h = np.stack([samples(z, pos(s, h * f)) for f in (0.22, 0.38, 0.5, 0.62, 0.78)], -1)
    core = np.stack(
        [samples(rgb, pos(s, h * f)) for f in (0.22, 0.38, 0.5, 0.62, 0.78)], -2
    ).astype("f4")
    shade = core.mean(-1)
    plane = (
        inner_h
        - inner_h.mean(1, keepdims=True)
        - inner_h.mean(2, keepdims=True)
        + inner_h.mean((1, 2), keepdims=True)
    )
    centre = np.median(inner_h, axis=(1, 2))
    low = heights[:, 0, :, 8:].min(-1)
    gap = centre[:, None] - low
    outside = heights[:, 1:, :, -4:].mean(-1)
    diff = centre[:, None, None] - outside
    a, b = diff[:, 1:].mean(-1).T
    add(
        plane.std((1, 2)),
        np.mean(np.abs(plane) < 0.22, (1, 2)),
        (gap > 0.6).mean(1),
        np.mean(gap, 1),
        np.maximum(gap[:, :3].mean(1), gap[:, -3:].mean(1)),
        np.mean(diff > 1.75, (1, 2)),
        diff.std((1, 2)),
        abs(a - b),
        (diff[:, 1:] > 0.9).mean(2).min(1),
        np.min(diff.mean(2), axis=1),
        np.median(np.abs(np.diff(shade, axis=1)), axis=(1, 2)),
        shade.std((1, 2)),
        np.mean(shade < 55, (1, 2)),
        np.mean(shade > 155, (1, 2)),
        np.mean((core[..., 1] - np.maximum(core[..., 0], core[..., 2])) > 6, (1, 2)),
        np.mean(np.ptp(core, axis=-1), (1, 2)),
        np.mean(heights[:, 0, :, 9:16].min(-1) < (centre[:, None] - 1.0), 1),
    )
    # Preserve which wall ends are aligned. Full-width joins can be visible
    # even where the central seam is in deep shade.
    left, right = x[:, 184], x[:, 185]
    add(
        (left < 0.45).astype(float) + (right < 0.45),
        right / width,
        width / x[:, 74].clip(0.4),
        np.abs(x[:, 15] - x[:, 45]),
        np.minimum(x[:, 15], x[:, 30]),
        np.maximum(0.0, x[:, 15] - x[:, 30]),
        x[:, 72] * x[:, 133],
        (x[:, 78] > 0.91) * clear[:, 1].mean(1),
    )
    ret = np.column_stack([x, *values])
    if not np.isfinite(ret).all():
        raise ValueError("Invalid section measurement")
    return np.round(ret, 4).astype("f4")
