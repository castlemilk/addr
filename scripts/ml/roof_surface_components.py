"""Find coherent elevated surfaces before deciding which house, if any, they belong to."""

import cv2
import numpy as np

from . import roof_eave_runs as runs
from . import roof_section_context as context
from .roof_oblique_eaves import samples


def register(p, z, g):
    """Estimate photo-to-height displacement from the upper eaves alone.

    Opposite walls must support the shift on both axes. Ground, tree and lower
    edges can vote for spurious offsets, especially on one side of a house.
    """
    xy = runs.wall.axes(p)
    span = np.roll(xy, -1, axis=0) - xy
    lengths = np.linalg.norm(span, axis=1)
    good = lengths * g >= 2
    if good.sum() < 4:
        return z, np.zeros(2)
    a = xy[good]
    d = span[good]
    normals = d[:, ::-1] * [1, -1] / lengths[good, None]
    line = a[:, None] + d[:, None] * np.linspace(0.14, 0.86, 11)[None, :, None]
    ds = np.arange(-2.25, 2.26, 0.125)
    h = samples(z, line[:, :, None] + normals[:, None, None] * ds[None, :, None] / g)
    # A signed step, filtered across each eave, not shadows or vertical texture.
    diff = h[:, :, :-4] - h[:, :, 4:]
    strength = np.median(diff, axis=1)
    offsets = ds[2:-2]
    pick = np.argmax(strength - 0.085 * abs(offsets), axis=1)
    mag = strength[np.arange(len(a)), pick]
    valid = mag > 0.84
    if valid.sum() < 4:
        return z, np.zeros(2)
    n = normals[valid]
    b = offsets[pick[valid]]
    if np.linalg.eigvalsh(n.T @ n).min() < 0.8:
        return z, np.zeros(2)
    delta = np.linalg.lstsq(n, b, rcond=None)[0]
    for _ in range(2):
        win = np.abs(n @ delta - b) < 0.41
        if win.sum() < 4 or np.linalg.eigvalsh(n[win].T @ n[win]).min() < 0.8:
            return z, np.zeros(2)
        delta = np.linalg.lstsq(n[win], b[win], rcond=None)[0]
    # Require an opposing eave across the house for each contributing normal.
    if (n[win] @ n[win].T).min(1).max() > -0.75 or not 0.23 <= np.linalg.norm(delta) <= 2.0:
        return z, np.zeros(2)
    return cv2.warpAffine(
        z,
        np.array([[1.0, 0.0, delta[0] / g], [0.0, 1.0, delta[1] / g]]),
        z.shape[::-1],
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    ), delta


def components(z, g):
    """Follow smooth surfaces in the height grid, without a footprint or a wall seed."""
    # One cell per quarter metre, including the same pixel-centre offset for both axes.
    stride = max(1, round(0.25 / g))
    h = np.ascontiguousarray(z[::stride, ::stride], dtype=np.float32)
    cell = g * stride
    step = max(1, round(0.25 / cell))
    slope = cv2.magnitude(
        cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3)
    ) / (8 * cell)
    # Use local relief rather than the height of the house as a ground estimate.
    radius = round(7 / cell) * 2 + 1
    floor = cv2.erode(h, np.ones((radius, radius), "uint8"))
    elevated = h - floor > 1.20
    seen = set()
    for limit in (0.38, 0.94):
        core = ((slope < limit) & elevated).astype("uint8")
        m = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((2 * step + 1,) * 2, "uint8"))
        for line in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            area = cv2.contourArea(line) * cell**2
            if not 3.0 <= area <= 235:
                continue
            x, y, w, b = cv2.boundingRect(line)
            if min(w, b) * cell < 1 or (x, y, w, b) in seen:
                continue
            seen.add((x, y, w, b))
            yield line[:, 0].astype(float) * stride, area, limit


def adjacent(p, z, g):
    """Put the measured perimeter into each plausible wall frame. Reject accidental contact."""
    xy = runs.wall.axes(p)
    delta = np.roll(xy, -1, axis=0) - xy
    lengths = np.linalg.norm(delta, axis=1)
    for pts, area, slope in components(z, g):
        centre = pts.mean(0)
        radius = np.linalg.norm(pts - centre, axis=1).max() + 1.5 / g
        for i in np.flatnonzero(lengths * g >= 1.75):
            a = xy[i]
            u = delta[i] / lengths[i]
            v = u[::-1] * [1, -1]
            mid = centre - a
            if not 0 < mid @ v < radius or not -radius < mid @ u < lengths[i] + radius:
                continue
            axis = np.stack([u, v])
            local = (pts - a) @ axis.T * g
            x, y = local.T
            # Compensate for the eroded derivative band without using a mapped neighbour edge.
            low, high = y.min(), y.max()
            if not (-0.4 <= low <= 1.45 and 1.3 <= high <= 14.6):
                continue
            span = lengths[i] * g
            neck = x[y < 1.48]
            if len(neck) < 3 or min(neck.max() + 0.45, span) - max(neck.min() - 0.45, 0) < 1.6:
                continue
            fill = area / max(0.1, np.ptp(x) * np.ptp(y))
            if fill < 0.48:
                continue
            offset = 0.56 if slope < 0.5 else 0.43
            lo, hi, d = x.min() - offset, x.max() + offset, high + offset
            w = hi - lo
            if not (2.35 <= w <= 32 and 10 <= d * w <= 245):
                continue
            if abs(lo) < 0.42:
                lo = 0.0
            if abs(hi - span) < 0.42:
                hi = span
            shared = min(hi, span) - max(lo, 0)
            if shared < 1.65 or shared / (hi - lo) < 0.23:
                continue
            yield int(i), a, axis, span, lo, hi, d, [fill, low, area / (w * d), slope]


def slope_evidence(p, edge, box, g, z):
    """Validate one contiguous plane, including a pitched bay, then test each side separately."""
    a, b, c, d = box
    u = (d - a) / np.linalg.norm(d - a)
    v = (b - a) / np.linalg.norm(b - a)
    width = np.linalg.norm(d - a) * g
    depth = np.linalg.norm(b - a) * g
    s = np.linspace(0.13, 0.87, 13)
    t = np.linspace(0.17, 0.83, 9)
    x, y = np.meshgrid(s * width, t * depth)
    fit = np.column_stack([x.ravel(), y.ravel(), np.ones(x.size)])
    core = samples(z, a + (fit[:, :2] @ np.stack([u, v])) / g)
    coef = np.linalg.lstsq(fit, core, rcond=None)[0]
    err = abs(core - fit @ coef)
    ok = err < max(0.3, np.median(err) * 2)
    if ok.sum() >= 20:
        coef = np.linalg.lstsq(fit[ok], core[ok], rcond=None)[0]
        err = abs(core - fit @ coef)
    starts = np.stack([b, a, d])
    ends = np.stack([c, b, c])
    n = np.stack([v, -u, u])
    rails = starts[:, None] + (ends - starts)[:, None] * s[None, :, None]
    ds = np.array([-0.70, -0.45, -0.25, 0, 0.25, 0.5, 0.8, 1.1])
    pts = rails[:, :, None] + (n[:, None, None] * ds[None, :, None]) / g
    rel = (pts - a) * g
    expected = (rel @ u) * coef[0] + (rel @ v) * coef[1] + coef[2]
    h = expected - samples(z, pts)
    drop = np.median(h[:, :, -2:], axis=2)
    edgefit = (abs(h[:, :, 0]) < 0.55) & (drop > 1.15)
    support = edgefit.mean(1)
    xy = runs.wall.axes(p)
    anchor = xy[edge]
    span = np.linalg.norm(xy[(edge + 1) % len(xy)] - anchor) * g
    lo = (a - anchor) @ u * g
    xs = np.linspace(max(0, -lo), min(width, span - lo), 19)[1:-1]
    off = np.arange(-0.875, 1.26, 0.125)
    link = a + (xs[:, None, None] * u + off[None, :, None] * v) / g
    join = samples(z, link) - (coef[2] + xs[:, None] * coef[0] + off * coef[1])
    gap = join[:, 5:].min(1) < -0.5
    contact = (join[:, 0] > 0.6) & (abs(join[:, -1]) < 0.52) & ~gap
    prop = float((err < 0.28).mean())
    cues = [
        prop,
        np.median(err),
        np.percentile(err, 90),
        abs(coef[0]),
        abs(coef[1]),
        coef[1],
        contact.mean(),
        gap.mean(),
        np.median(join[:, 0]),
        np.median(join[:, -1]),
    ]
    for stat in [support, np.median(drop, 1), (drop > 1.8).mean(1), abs(h[:, :, 0]).mean(1)]:
        cues.extend([stat[0], min(stat[1:]), max(stat[1:])])
    return cues


def detect(p, rgb, g, z, neighbours, seams=()):
    if (
        z is None
        or neighbours is None
        or not np.isfinite(g)
        or not 0.04 <= g <= 0.25
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or z.shape != rgb.shape[:2]
        or not np.isfinite(z).all()
        or p.geom_type != "Polygon"
        or p.is_empty
        or not p.is_valid
        or p.interiors
        or len(p.exterior.coords) > 64
    ):
        return []
    z, delta = register(p, z, g)
    found = []
    seen = set()
    for item in adjacent(p, z, g):
        proposal = runs.refine(item, rgb, z, g)
        if not proposal:
            continue
        geo = runs.shape(p, g, proposal)
        if not geo:
            continue
        i, box, _, full, extra = geo
        key = (i, *np.rint(box.ravel() * g * 5))
        if key in seen or np.minimum(box, np.array(z.shape[::-1]) - 1 - box).min() * g < 1.55:
            continue
        seen.add(key)
        clearance = runs.wall.clearance(p, box, g, neighbours, seams)
        if clearance in ("unknown", "seam"):
            continue
        quality = slope_evidence(p, i, box, g, z)
        if quality[0] < 0.48 or max(quality[10:13]) < 0.38:
            continue
        found.append(
            dict(
                edge=i,
                part=box.tolist(),
                outline=list(full.exterior.coords),
                x=np.round(extra + quality, 5).tolist(),
                clearance=clearance,
                shift=delta.tolist(),
            )
        )
    evidence = context.evidence(p, rgb, g, z, found)
    for q, m in zip(found, evidence, strict=True):
        q["context"] = m
    return found
