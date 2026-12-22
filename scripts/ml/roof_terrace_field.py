"""A roof-aligned RGB field for both directions of a terrace wall, its ends, and an upper level."""

from dataclasses import dataclass

import cv2
import numpy as np

from .roof_terrace_rims import axis_basis

SIZE = 112


@dataclass
class Frame:
    basis: np.ndarray
    center: np.ndarray
    step: float

    def pixels(self, xy):
        return (np.asarray(xy) - self.center) @ self.basis.T / self.step + (SIZE - 1) / 2

    def source(self, xy):
        return (np.asarray(xy) - (SIZE - 1) / 2) @ self.basis * self.step + self.center


def chip(views, roof, g):
    basis = axis_basis(views[0])
    xy = np.asarray(roof.exterior.coords) @ basis.T
    center = 0.5 * (xy.min(0) + xy.max(0)) @ basis
    step = (max(np.ptp(xy, axis=0).max() * g, 10.0) + 2.8) / SIZE / g
    frame = Frame(basis, center, step)
    corner = frame.source([0, 0])

    def warp(view):
        a = basis.T * (step * view.scale)
        inv = np.column_stack((a, (corner - view.origin) * view.scale))
        return cv2.warpAffine(
            view.rgb,
            inv,
            (SIZE, SIZE),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )

    first = warp(views[0])
    second = (
        np.median(np.stack([warp(v) for v in views[1:]]), 0).astype(np.uint8)
        if len(views) > 1
        else first
    )
    mask = np.zeros((SIZE, SIZE), np.uint8)
    for ring, value in [(roof.exterior, 255), *[(q, 0) for q in roof.interiors]]:
        cv2.fillPoly(
            mask, [np.rint(frame.pixels(ring.coords) * 16).astype(np.int32)], value, shift=4
        )
    meta = np.stack(
        (
            mask,
            np.full_like(mask, min(255, round(g * step * 420))),
            np.full_like(mask, 255 if len(views) > 1 else 0),
        ),
        -1,
    )
    return np.concatenate([first, second, meta], axis=2).transpose(2, 0, 1), frame


def measured_targets(row, frame):
    g = row["metresPerPixel"]
    line = np.zeros((3, SIZE, SIZE), np.uint8)
    for label in row["internalLines"]:
        if label["kind"] != "terrace-step":
            continue
        p = frame.pixels(label["points"])
        d = p[1] - p[0]
        direction = np.arctan2(d[1], d[0])
        xy = np.rint(p * 16).astype(np.int32)
        for k, w in enumerate((np.cos(direction) ** 2, np.sin(direction) ** 2)):
            if w > 0.09:
                cv2.line(line[k], tuple(xy[0]), tuple(xy[1]), int(255 * w), 2, cv2.LINE_AA, 4)
        for pt in xy:
            cv2.circle(line[2], tuple(pt), 20, 255, -1, cv2.LINE_AA, 4)
    sigma = np.clip(0.22 / (g * frame.step), 0.55, 1.6)
    for k in range(3):
        line[k] = cv2.GaussianBlur(line[k], (0, 0), sigma)
    tri = np.array(row["survey"]["triangles"])
    heights = tri[:, :, 2].mean(1)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flat = abs(normal[:, 2]) > 0.98 * np.linalg.norm(normal, axis=1)
    area = abs(normal[:, 2])
    order = np.argsort(heights)
    base = heights[order[np.searchsorted(np.cumsum(area[order]), 0.12 * area.sum())]]
    upper = np.zeros((SIZE, SIZE), np.uint8)
    rings = frame.pixels(tri[:, :, :2] * [1 / g, -1 / g] + np.array(row["survey"]["pixelOrigin"]))
    scale = np.rint(rings * 16).astype(np.int32)
    for i in order:
        cv2.fillConvexPoly(
            upper, scale[i], 255 if flat[i] and heights[i] > base + 0.55 else 0, shift=4
        )
    return np.concatenate([line, upper[None]])


def infer(network, x):
    network.setInput(x[None].astype(np.float32) / 255)
    logits = network.forward()[0]
    return 1 / (1 + np.exp(-np.clip(logits, -30, 30)))


def sample(channels, points):
    xy = np.asarray(points, np.float32)
    return np.stack(
        [
            cv2.remap(ch, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            for ch in channels
        ],
        axis=-1,
    )


def direction_fields(paths):
    d = paths[:, 1] - paths[:, 0]
    size = np.linalg.norm(d, axis=1)
    u = d / np.maximum(size[:, None], 1.0e-7)
    normal = u[:, ::-1] * [-1, 1]
    return u, normal, size


def lines_from_grid(grid, frame, g, roof):
    """Follow peaks along each rectified roof axis and meet a photographed return or eave."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    from shapely.geometry import LineString

    cell = frame.step * g
    result = []
    widths = [3, max(5, int(round(1.25 / cell)))]
    eave = frame.pixels(roof.exterior.coords)
    holes = [frame.pixels(h.coords) for h in roof.interiors]
    source_bound = roof.buffer(0.0004 / g)
    for dim in (0, 1):
        heat = grid[dim] if dim == 0 else grid[dim].T
        transverse = grid[1 - dim] if dim == 0 else grid[1 - dim].T
        core = uniform_filter1d(heat, widths[0], axis=1, mode="nearest")
        long = uniform_filter1d(heat, widths[1], axis=1, mode="nearest")
        ridge = long >= maximum_filter1d(long, max(3, int(round(0.85 / cell)) | 1), axis=0) - 0.008
        peaks = []
        for cut in (0.09, 0.20, 0.36, 0.56):
            active = (core >= cut) & ridge
            active = cv2.morphologyEx(
                active.astype(np.uint8),
                cv2.MORPH_CLOSE,
                np.ones((1, max(2, int(round(0.70 / cell)))), np.uint8),
            )
            for y in np.flatnonzero(active.any(1)):
                indices = np.flatnonzero(np.diff(np.r_[0, active[y].astype(int), 0]))
                for a, b in indices.reshape(-1, 2):
                    if (b - a) * cell < 1.65:
                        continue
                    peaks.append((float(np.mean(core[y, a:b])), y, a, b - 1))
        taken = set()
        for _strength, y, a, b in sorted(peaks, reverse=True):
            key = (round(y * cell / 0.4), round(a * cell / 0.65), round(b * cell / 0.65))
            if key in taken:
                continue
            taken.add(key)
            if len(taken) > 110:
                break
            lo = max(0, y - 2)
            hi = min(SIZE, y + 3)
            profile = np.mean(heat[lo:hi, a : b + 1], axis=1)
            mass = np.maximum(0, profile - 0.65 * profile.max())
            pos = np.average(np.arange(lo, hi), weights=mass) if mass.sum() else float(y)
            intersections = []
            for ring in [eave, *holes]:
                coords = ring if dim == 0 else ring[:, ::-1]
                first, nxt = coords[:-1], coords[1:]
                cross = (first[:, 1] > pos) != (nxt[:, 1] > pos)
                f = first[cross]
                d = (nxt - first)[cross]
                intersections.extend((f[:, 0] + (pos - f[:, 1]) * d[:, 0] / d[:, 1]).tolist())
            cross_heat = np.max(transverse[lo:hi], axis=0)
            signals = cross_heat + 0.50 * np.max(
                (grid[2] if dim == 0 else grid[2].T)[lo:hi], axis=0
            )
            joints = np.flatnonzero(
                (signals >= maximum_filter1d(signals, 5) - 0.0001) & (signals > 0.25)
            )
            borders = np.array(intersections)
            for snap in (False, True):
                ends = [float(a), float(b)]
                if snap:
                    for i, value in enumerate(ends):
                        choices = np.r_[borders, joints]
                        if not len(choices):
                            continue
                        idx = np.argmin(abs(choices - value))
                        if abs(choices[idx] - value) * cell < min(
                            1.6, 0.22 * (b - a) * cell + 0.35
                        ):
                            ends[i] = float(choices[idx])
                if (ends[1] - ends[0]) * cell < 1.65:
                    continue
                xy = np.array([[ends[0], pos], [ends[1], pos]])
                pts = frame.source(xy if dim == 0 else xy[:, ::-1])
                geom = LineString(pts)
                if source_bound.covers(geom):
                    result.append(pts)
                else:
                    clipped = roof.intersection(geom)
                    parts = getattr(clipped, "geoms", (clipped,))
                    hits = [
                        q
                        for q in parts
                        if q.geom_type == "LineString"
                        and q.length > 0.78 * geom.length
                        and q.length * g >= 1.65
                    ]
                    if hits:
                        result.append(np.asarray(max(hits, key=lambda q: q.length).coords)[[0, -1]])
    return result


def shifted_native(grid, frame, g, paths):
    if not len(paths):
        return []
    xy = frame.pixels(paths)
    u, n, size = direction_fields(xy)
    stations = xy[:, :1] + (xy[:, 1:] - xy[:, :1]) * np.linspace(0.10, 0.90, 9)[None, :, None]
    offsets = np.arange(-1.35, 1.36, 0.27)
    xy2 = stations[:, :, None, :] + n[:, None, None, :] * offsets[None, None, :, None] / (
        frame.step * g
    )
    z = sample(grid[:2], xy2.reshape(len(xy), -1, 2)).reshape(len(xy), 9, len(offsets), 2)
    support = (z * (u**2)[:, None, None, :]).sum(3).mean(1)
    score = support - 0.028 * abs(offsets)
    idx = score.argmax(1)
    chosen = offsets[idx]
    keep = (abs(chosen) > 0.24) & (support[np.arange(len(xy)), idx] > support[:, 5] + 0.035)
    return list(paths[keep] + (n[keep] @ frame.basis)[:, None, :] * chosen[keep, None, None] / g)


def evidence(grid, frame, g, paths):
    xy = frame.pixels(paths)
    u, n, size = direction_fields(xy)
    length = frame.step * g
    q = xy[:, :1] + (xy[:, 1:] - xy[:, :1]) * np.linspace(0.04, 0.96, 15)[None, :, None]
    offsets = np.array([-1.6, -0.9, -0.45, 0, 0.45, 0.9, 1.6])
    stations = q[:, :, None, :] + n[:, None, None, :] * offsets[None, None, :, None] / length
    z = sample(grid, stations.reshape(len(q), -1, 2)).reshape(len(q), 15, len(offsets), 4)
    directional = (z[:, :, :, :2] * (u**2)[:, None, None, :]).sum(3)
    c = directional[:, :, 3]
    opposite = (z[:, :, :, :2] * (1 - u**2)[:, None, None, :]).sum(3)
    e = np.stack(
        [xy[:, 0] - u * 0.75 / length, xy[:, 1] + u * 0.75 / length, xy[:, 0], xy[:, 1]], axis=1
    )
    ends = sample(grid, e)
    end_corners = ends[:, 2:, 2]
    outside = (ends[:, :2, :2] * (u**2)[:, None, :]).sum(2)
    mid = c.mean(1)
    span = directional.mean(1)
    height = z[:, :, :, 3]
    stdev = np.median(abs(height[:, :, 1] - height[:, :, 5]), axis=1)
    votes = np.column_stack(
        [
            mid,
            np.quantile(c, 0.2, axis=1),
            np.quantile(c, 0.8, axis=1),
            c.min(1),
            np.mean(c > 0.40, axis=1),
            mid - np.maximum(span[:, 2], span[:, 4]),
            mid - np.maximum(span[:, 1], span[:, 5]),
            mid - 0.5 * (span[:, 0] + span[:, 6]),
            np.max(span, axis=1) - mid,
            opposite[:, :, 3].mean(1),
            outside.min(1),
            outside.max(1),
            end_corners.min(1),
            end_corners.max(1),
            stdev,
            np.abs(np.median(height[:, :, 0] - height[:, :, 6], axis=1)),
            np.maximum(height[:, :, 1].mean(1), height[:, :, 5].mean(1)),
            np.minimum(height[:, :, 1].mean(1), height[:, :, 5].mean(1)),
        ]
    )
    return votes.astype(np.float32)


def proposals(network, views, roof, g, form):
    from shapely.geometry import LineString

    from . import roof_terrace_rims as rims

    chip_, frame = chip(views, roof, g)
    grid = infer(network, chip_)
    raw, raw_info = rims.propose(views, roof, g)
    paths = list(raw)
    source = list(np.zeros(len(raw), int))
    paths.extend(lines_from_grid(grid, frame, g, roof))
    source.extend([1] * (len(paths) - len(source)))
    bounds = roof.buffer(0.0002 / g)
    shifts = shifted_native(grid, frame, g, raw)
    paths.extend(p for p in shifts if bounds.covers(LineString(p)))
    source.extend([2] * (len(paths) - len(source)))
    seen = set()
    keep = []
    for i, path in enumerate(paths):
        key = tuple(sorted(map(tuple, np.rint(path * g / 0.20).astype(int))))
        if key not in seen:
            keep.append(i)
            seen.add(key)
    if not keep:
        return np.empty((0, 2, 2)), np.empty((0, 0)), 0
    p = np.asarray(paths)[keep]
    s = np.asarray(source)[keep]
    info = np.zeros((len(paths), 7))
    if len(raw):
        info[: len(raw)] = raw_info
    info = info[keep]
    # Score new field traces and the original optical runs with identical features.
    v = views[0]
    d = v.sample(v.distance, (p - v.origin) * v.scale, [-0.48, 0, 0.48], 13)
    interior = ((d[:, :, 1] > 0.28).mean(1) >= 0.76) & ((d.min(2) > 0.15).mean(1) >= 0.64)
    p, info, s = p[interior], info[interior], s[interior]
    xx = []
    width = 0
    for i in range(0, len(p), 128):
        q = p[i : i + 128]
        ctx = info[i : i + len(q)]
        x = rims.parent.describe(views, q, np.where(ctx[:, 1] == 2, 1, 0))
        width = x.shape[1]
        around = np.stack([rims.neighbourhood(v, q) for v in views])
        native = np.column_stack(
            [
                x,
                ctx,
                around.min(0),
                around.max(0),
                np.tile(np.r_[form, len(views), np.log1p(roof.area * g * g)], (len(q), 1)),
            ]
        )
        xx.append(
            np.column_stack(
                [
                    native,
                    evidence(grid, frame, g, q),
                    s[i : i + len(q)],
                    np.tile(
                        [grid[0].max(), grid[1].max(), np.mean(grid[3][chip_[6] > 127])],
                        (len(q), 1),
                    ),
                ]
            )
        )
    return p, np.vstack(xx).astype(np.float32) if xx else np.empty((0, 0)), width
