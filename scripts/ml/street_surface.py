"""Local, photographic checks along a frontage. No height model, downloads or writes to imagery."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from .street_frontage import ORIGIN, SCALE, Frontage
from .training.tree_aerial_features import ZOOM, Archive

# A pixel is ~0.236 m at this latitude. Subpixel sampling adds no extra imagery.
STEP = 0.25


def pixel_grid(xy):
    """Sample image pixel centres using the original tile CRS and double precision."""
    lon, lat = np.moveaxis(xy / SCALE + ORIGIN, -1, 0)
    size = 256 * (1 << ZOOM)
    return (
        (lon + 180) / 360 * size - 0.5,
        (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) * 0.5 * size - 0.5,
    )


class RoadPhotos(Archive):
    def __init__(self, root):
        super().__init__(root)
        # Bound decoded tiles even for an entire suburb.
        self.tile = lru_cache(maxsize=224)(self._load)

    def sample(self, edge: Frontage):
        across = np.arange(-1, edge.distance + 3, STEP)
        along = np.arange(-5, edge.length + 5, STEP)
        xs, ys = pixel_grid(edge.xy(along[None, :], across[:, None]))
        left, right = int(xs.min() // 256), int((xs.max() + 1) // 256)
        top, bottom = int(ys.min() // 256), int((ys.max() + 1) // 256)
        if any(
            (i, j) not in self.index for i in range(left, right + 1) for j in range(top, bottom + 1)
        ):
            return None
        pixels = np.vstack(
            [
                np.hstack([self.tile(i, j) for i in range(left, right + 1)])
                for j in range(top, bottom + 1)
            ]
        )
        sample = cv2.remap(
            pixels,
            (xs - left * 256).astype(np.float32),
            (ys - top * 256).astype(np.float32),
            cv2.INTER_LINEAR,
        )
        if sample[:, :, 3].min() != 255 or np.ptp(sample[:, :, :3]) < 2:
            return None
        return along, across, sample[:, :, :3].astype(np.float32)


def runs(mask):
    limits = np.flatnonzero(np.diff(mask.astype(int), prepend=0, append=0))
    return [(int(a), int(b)) for a, b in limits.reshape(-1, 2)]


def signals(rgb):
    r, g, b = np.moveaxis(rgb, -1, 0)
    light = 0.3 * r + 0.59 * g + 0.11 * b
    green = (2 * g - r - b > 12) & (g >= r - 2)
    dark = light < 49
    # In this imagery grey asphalt is bluer and less textured than dry grass.
    neutral = (b >= g - 3) & (b >= r - 12) & (abs(g - r) < 16) & ~green & ~dark
    mean = cv2.blur(light, (3, 3))
    detail = np.abs(light - mean)
    road = neutral & (light <= 145) & (detail < 15)
    concrete = (light > 127) & (abs(g - r) < 17) & (b >= g - 19) & ~green
    return light, green, dark, neutral, road, concrete


def road_edge(edge, along, across, light, road):
    """Vote for a change INTO a sustained road surface at separate transects.

    Looking only at a road's mapped axis misses offset carriageways. A bright
    channel before asphalt is evidence, as is a vegetation-to-asphalt change.
    Ignore the second side of a road. Refuse conflicting or one-off readings.
    """
    inside = (along >= 0) & (along <= edge.length)
    score = np.zeros_like(light)
    lo = max(1, edge.distance - (11 if edge.arterial else 7))
    hi = edge.distance - 1.15
    for i in np.flatnonzero((across >= lo) & (across <= hi)):
        before = road[i - 5 : i - 1].mean(axis=0)
        after = road[i + 1 : i + 8].mean(axis=0)
        peak = light[i - 1 : i + 2].max(axis=0)
        contrast = np.clip((peak - light[i + 2 : i + 7].mean(axis=0) - 11) / 34, 0, 1)
        # A car, painted line or front path cannot vote from intensity alone.
        score[i] = np.where((after >= 0.57) & (before <= 0.5), after - before + contrast * 0.65, 0)
    if not score.any():
        return None
    smooth = cv2.blur(score, (3, 3))
    lane = np.argmax(smooth, axis=0)
    votes = (smooth.max(axis=0) > 0.46) & inside
    counts = np.convolve(np.bincount(lane[votes], minlength=len(across)), np.ones(5), mode="same")
    centre = int(np.argmax(counts + smooth[:, inside].mean(axis=1)))
    agree = votes & (abs(lane - centre) <= 2)
    span = np.ptp(along[agree]) if agree.any() else 0
    if (
        agree.sum() < max(9, inside.sum() * 0.22)
        or span < 0.36 * edge.length
        or agree.sum() < 0.57 * votes.sum()
    ):
        return None
    location = int(np.median(lane[agree]))
    # The low edge of the light channel belongs to the road.
    depth = float(across[location] - STEP)
    if depth < 1 or abs(edge.drift) * edge.length > 3.5:
        return None
    if depth > 8:
        # A service lane can run between the parcel and a distant mapped
        # arterial. An intervening wide asphalt band could also be parking.
        # In either case, projecting to the main carriageway is misleading.
        nearer = road[:, inside]
        parallel = (nearer.mean(axis=1) > 0.30) & (across >= STEP) & (across < depth - 1.5)
        for a, b in runs(parallel):
            if (b - a) * STEP < 3.0:
                continue
            through = nearer[a:b].mean(axis=0) > 0.55
            if through.mean() >= 0.25:
                return None
    return depth, float(agree.sum() / inside.sum())


def path_band(edge, across, pavement, depth):
    """A continuous parallel band needs dry/green/obscured ground between it and the road."""
    options = []
    for start, end in runs(pavement.mean(axis=1) >= 0.45):
        left, right = across[start] - STEP / 2, across[end - 1] + STEP / 2
        if not (0.7 <= right - left <= 2.75 and right < depth - 0.65 and left >= -0.6):
            continue
        on_trail = edge.trail is not None and abs(edge.trail - (left + right) / 2) < 1.75
        if not on_trail and (left > 1.9 or left < -0.25):
            continue
        continuous = pavement[start:end].mean(axis=0) >= 0.7
        share = float(continuous.mean())
        if share < (0.4 if on_trail else 0.55):
            continue
        span = np.flatnonzero(continuous)
        if len(span) < 5 or np.ptp(span) < 0.68 * len(continuous):
            continue
        options.append((share, max(0.0, float(left)), float(right)))
    return max(options, default=None)


def crossings(along, across, pavement, depth, path, length):
    """Require a paved run through the verge, including both ends at the parcel and road."""
    active = (across >= 0) & (across <= depth - STEP)
    if path is not None:
        _, left, right = path
        active &= (across < left) | (across > right)
    if active.sum() < 5:
        return []
    slices = pavement[active]
    through = (
        (slices.mean(axis=0) >= 0.72)
        & (slices[:3].mean(axis=0) >= 0.5)
        & (slices[-3:].mean(axis=0) >= 0.5)
    )
    continuous = np.convolve(through.astype(int), np.ones(5), mode="same") >= 3
    spans = []
    for a, b in runs(continuous):
        left, right = (
            max(0.0, float(along[a] - STEP / 2)),
            min(length, float(along[b - 1] + STEP / 2)),
        )
        if 1.75 <= right - left <= 8.5 and right - left < 0.75 * length:
            spans.append((left, right))
    return spans


def cover_grid(remaining, green, dark, across, along, length, width):
    """Summarise 1 m cells without retaining colours, pixels or a reusable image."""
    rows, cols = max(1, round(width)), max(1, round(length))
    select = np.ix_((across >= 0) & (across < width), (along >= 0) & (along < length))

    def coverage(pixels):
        mask = (remaining & pixels)[select].astype(np.float32)
        fraction = cv2.resize(mask, (cols, rows), interpolation=cv2.INTER_AREA)
        return "".join(str(int(k)) for k in np.rint(fraction * 9).flat)

    return {"rows": rows, "columns": cols, "green": coverage(green & ~dark), "dark": coverage(dark)}


def measure(edge, sample):
    if sample is None:
        return None
    along, across, rgb = sample
    light, green, dark, neutral, road, concrete = signals(rgb)
    evidence = road_edge(edge, along, across, light, road)
    if evidence is None:
        return None
    width, share = evidence
    on_lot_edge = (along >= 0) & (along < edge.length)
    path = path_band(edge, across, neutral[:, on_lot_edge], width)
    paved = crossings(along, across, neutral | concrete, width, path, edge.length)
    remaining = on_lot_edge[None, :] & (across[:, None] >= 0) & (across[:, None] < width)
    path_width = 0.0
    if path is not None:
        _, a, b = path
        path_width = b - a
        remaining[(across >= a) & (across < b)] = False
    for start, end in paved:
        remaining[:, (along >= start) & (along < end)] = False
    if not remaining.any():
        return None
    crossing_length = sum(end - start for start, end in paved)
    area = (width - path_width) * (edge.length - crossing_length)
    return {
        "grid": cover_grid(remaining, green, dark, across, along, edge.length, width),
        "width": width,
        "support": round(share, 3),
        "area": round(edge.length * width, 2),
        "path": list(path[1:]) if path else None,
        "pathArea": round(path_width * edge.length, 2),
        "crossings": paved,
        "crossingArea": round(crossing_length * (width - path_width), 2),
        "remaining": round(area, 2),
        "green": round(area * float((green & ~dark)[remaining].mean()), 2),
        "dark": round(area * float(dark[remaining].mean()), 2),
    }
