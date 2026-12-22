"""Find roof valleys where two earlier-flight faces meet, in any horizontal direction."""

from functools import cached_property

import numpy as np
from shapely import contains_xy
from shapely.geometry import LineString

from . import roof_surface_crests as surfaces

unit = surfaces.unit
normal = surfaces.normal
SPACING = 0.32
FEATURES = (
    *surfaces.base.FEATURES,
    "quarter_contrast",
    "median_contrast",
    "lit_fraction",
    "consistent_polarity",
    "fraction_with_trough",
    "fraction_on_plane",
    "fraction_on_crest",
    "centre_error",
    "endpoint_support",
)
PHOTO_FEATURES = (
    "quarter_contrast",
    "median_contrast",
    "lit_fraction",
    "consistent_polarity",
    "reentrant_outlet",
    "convex_outlet",
    "alignment_to_eave",
    "length",
    "native_seam_overlap",
    "parallel_texture",
    "dark_channel",
    "tonal_consistency",
)


def reflex_vertices(roof, g):
    exterior = roof.simplify(0.32 / g).exterior
    pts = np.asarray(exterior.coords)[:-1] * g
    sides = np.roll(pts, -1, axis=0) - pts
    sides /= np.maximum(np.linalg.norm(sides, axis=1)[:, None], 1e-8)
    prev = np.roll(sides, 1, axis=0)
    cross = (prev[:, 0] * sides[:, 1] - prev[:, 1] * sides[:, 0]) * (1 if exterior.is_ccw else -1)
    return pts[cross < -0.38], pts[cross > 0.38], sides


class Frame:
    def __init__(self, photo, roof, g, xyz, original):
        self.roof, self.g, self.xyz = roof, g, xyz
        self.image = surfaces.base.parent.Aerial(photo, roof, g, original)
        self.reflex, self.convex, self.sides = reflex_vertices(roof, g)
        self.planes = surfaces.Planes(xyz) if xyz is not None and len(xyz) >= 50 else None
        self.ring = np.asarray(roof.exterior.coords) * g

    @cached_property
    def photo_lines(self):
        return self.image.lines

    @cached_property
    def optical_axes(self):
        p = self.photo_lines
        v = p[:, 1] - p[:, 0]
        return v / np.maximum(np.linalg.norm(v, axis=1)[:, None], 1e-8)

    def within(self, p):
        return self.roof.buffer(0.025 / self.g).covers(LineString(p / self.g))


def measured_votes(f):
    ring = f.ring
    x = np.arange(ring[:, 0].min(), ring[:, 0].max(), SPACING)
    y = np.arange(ring[:, 1].min(), ring[:, 1].max(), SPACING)
    xy = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    xy = xy[contains_xy(f.roof, xy[:, 0] / f.g, xy[:, 1] / f.g)]
    votes = []
    axes = []
    for theta in np.arange(4) * np.pi / 4:
        side = np.array([np.cos(theta), np.sin(theta)])
        delta = 0.82 * side
        a, b = xy - delta, xy + delta
        ga, za, va = f.planes.sample(a)
        gb, zb, vb = f.planes.sample(b)
        diff = gb - ga
        norm = np.maximum(np.linalg.norm(diff, axis=1), 1e-6)
        n = diff / norm[:, None]
        # Intersect the faces in 3D. Their difference in gradients gives the
        # direction across the trough, including unequal pitches and oblique hips.
        shift = (za + ga @ delta - zb + gb @ delta) / norm
        loc = xy + shift[:, None] * n
        good = va & vb & (norm > 0.25) & (norm < 3.1) & (n @ side > 0.86) & (abs(shift) < 0.34)
        good &= ((ga * n).sum(1) < -0.10) & ((gb * n).sum(1) > 0.10)
        good &= contains_xy(f.roof, a[:, 0] / f.g, a[:, 1] / f.g) & contains_xy(
            f.roof, b[:, 0] / f.g, b[:, 1] / f.g
        )
        if not good.any():
            continue
        q = loc[good]
        _, h, ok = f.planes.sample(q)
        predicted = za[good] + ((q - a[good]) * ga[good]).sum(1)
        ok &= (h - predicted > -0.15) & (h - predicted < 0.24)
        votes.extend(q[ok])
        axes.extend(n[good][ok][:, ::-1] * [-1, 1])
    return np.asarray(votes).reshape(-1, 2), np.asarray(axes).reshape(-1, 2)


def tracks(f):
    xy, directions = measured_votes(f)
    if len(xy) < 5:
        return []
    # Quantisation only finds neighbours. The final bearing and extent come
    # from the original, unrounded intersection positions.
    angles = (
        np.round((np.arctan2(directions[:, 1], directions[:, 0]) % np.pi) / np.deg2rad(5)).astype(
            int
        )
        % 36
    )
    seeds = set()
    for angle in np.unique(angles):
        u = np.array([np.cos(np.deg2rad(5 * angle)), np.sin(np.deg2rad(5 * angle))])
        distances = np.rint(xy[angles == angle] @ normal(u) / 0.44).astype(int)
        for k in np.unique(distances):
            seeds.add((angle, k))
    found = []
    for angle, k in sorted(seeds):
        theta = np.deg2rad(5 * angle)
        u = np.array([np.cos(theta), np.sin(theta)])
        n = normal(u)
        sel = (abs(directions @ u) > 0.969) & (abs(xy @ n - k * 0.44) < 0.49)
        if sel.sum() < 6:
            continue
        coords = xy[sel]
        t = coords @ u
        d = coords @ n
        idx = np.argsort(t)
        for group in np.split(idx, np.flatnonzero(np.diff(t[idx]) > 0.75) + 1):
            if len(group) < 6 or np.ptp(t[group]) < 1.65:
                continue
            bins = np.floor((t[group] - t[group].min()) / 0.34).astype(int)
            _, starts = np.unique(bins, return_index=True)
            chunks = np.split(group, starts[1:])
            ts = np.array([np.median(t[c]) for c in chunks])
            ds = np.array([np.median(d[c]) for c in chunks])
            if len(ts) < 6 or len(ts) * 0.34 < 0.72 * np.ptp(ts):
                continue
            coeff = np.polyfit(ts - ts.mean(), ds, 1)
            err = abs(ds - np.polyval(coeff, ts - ts.mean()))
            keep = err <= max(0.10, 2.5 * np.median(err))
            if keep.sum() < 5 or np.quantile(err, 0.85) > 0.23:
                continue
            coeff = np.polyfit(ts[keep] - ts.mean(), ds[keep], 1)
            ends = np.array([min(ts[keep]), max(ts[keep])])
            p = ends[:, None] * u + np.polyval(coeff, ends - ts.mean())[:, None] * n
            if np.ptp(ends) >= 1.68 and f.within(p):
                found.append(p)
    # One physical intersection can vote in neighbouring direction bins.
    distinct = []
    for p in sorted(found, key=lambda q: -unit(q)[1]):
        if not any(near(p, q, 0.47, 0.58) for q in distinct):
            distinct.append(p)
    return distinct


def near(p, q, width, share):
    u, length = unit(p)
    v, s = unit(q)
    if abs(u @ v) < 0.962:
        return False
    t = np.sort((q - p[0]) @ u)
    overlap = min(length, t[1]) - max(0.0, t[0])
    if overlap < share * min(length, s):
        return False
    offset = abs((q.mean(0) - p.mean(0)) @ normal(u))
    return offset < width


def sections(f, p):
    u, length = unit(p)
    n = normal(u)
    positions = p[0] + np.linspace(0.12, 0.88, 7)[:, None] * length * u
    # Extrapolated left/right planes must actually meet at the drawn line.
    half = 0.72
    ga, za, va = f.planes.sample(positions - half * n)
    gb, zb, vb = f.planes.sample(positions + half * n)
    _, zc, vc = f.planes.sample(positions)
    left, right = ga @ n, gb @ n
    diff = right - left
    centre = (za + half * left - zb + half * right) / np.maximum(abs(diff), 1e-4) * np.sign(diff)
    low = za + half * left + centre * left
    valid = va & vb & vc
    trough = valid & (left < -0.10) & (right > 0.10) & (abs(centre) < 0.45) & (abs(low - zc) < 0.24)
    crest = valid & (left > 0.10) & (right < -0.10) & (abs(centre) < 0.45) & (abs(low - zc) < 0.24)
    plane = valid & (abs(diff) < 0.13) & (abs(za + half * left - zb + half * right) < 0.13)
    return trough, crest, plane, centre, valid


def physical_features(f, p):
    base = surfaces.base.features(f.xyz, p)
    if base is None:
        return None
    trough, crest, plane, centre, valid = sections(f, p)
    return np.r_[
        base,
        surfaces.light(f.image, p),
        trough.mean(),
        plane.mean(),
        crest.mean(),
        min(float(np.median(abs(centre[trough]))), 0.6) if trough.any() else 0.6,
        (trough[:2].mean() + trough[-2:].mean()) / 2,
    ]


def optical_features(f, p):
    u, length = unit(p)
    n = normal(u)

    def corner(pts):
        if len(pts) == 0:
            return 0.0
        rel = pts[None, :, :] - p[:, None, :]
        axial = (rel @ u) * np.array([[-1], [1]])
        return float(
            np.max(
                np.exp(
                    -abs(rel @ n) / 0.55 - np.maximum(axial, 0) / 2.4 - np.maximum(-axial, 0) / 0.63
                )
            )
        )

    t = np.sort((f.photo_lines - p[0]) @ u, axis=1)
    overlap = np.maximum(0, np.minimum(t[:, 1], length) - np.maximum(0, t[:, 0])) / length
    alignment = abs(f.optical_axes @ u) > 0.976
    off = abs((f.photo_lines.mean(axis=1) - p.mean(0)) @ n)
    xy = p[0] + np.linspace(0.12, 0.88, 15)[:, None] * length * u
    a, mid, b = [f.image.sample(xy + d * n) for d in (-0.35, 0, 0.35)]
    tone = np.nan_to_num(
        np.array([np.nanmedian(np.minimum(a, b) - mid), abs(np.nanmean(np.sign(a - b)))])
    )
    return np.r_[
        surfaces.light(f.image, p),
        corner(f.reflex),
        corner(f.convex),
        max(abs(f.sides @ u)),
        length,
        np.max(np.where(alignment & (off < 0.4), overlap, 0), initial=0),
        np.sum(alignment & (off > 0.55) & (off < 2.2) & (overlap > 0.40)),
        tone,
    ]


def extend_to_return(f, p):
    """Intersect a photographed crease with the concave eave it drains towards."""
    if not len(f.reflex):
        return p
    candidates = []
    for i in (0, 1):
        u, _ = unit(p[[1 - i, i]])
        rel = f.reflex - p[i]
        gap = rel @ u
        side = abs(rel @ normal(u))
        for j in np.flatnonzero((gap >= -0.48) & (gap < 1.75) & (side < 0.40)):
            q = p.copy()
            q[i] = f.reflex[j]
            if unit(q)[1] >= 1.65 and abs(unit(q)[0] @ unit(p)[0]) > 0.985 and f.within(q):
                candidates.append((side[j] + 0.18 * abs(gap[j]), q))
    return min(candidates, key=lambda x: x[0])[1] if candidates else p


def photo_candidates(f):
    records = []
    for p in f.photo_lines:
        if unit(p)[1] < 1.75 or not f.within(p):
            continue
        extended = extend_to_return(f, p)
        records.append(extended)
        if np.max(abs(extended - p)) > 0.3:
            records.append(p)
    return records
