"""Flag a short end of a long, narrow roof for review on a wider native capture."""

import numpy as np
from shapely import Polygon

from .roof_eave_routing import valid_photo


def continuation(p, rgb, g):
    """Mark continuous material beyond a submitted end. No endpoint is approved
    by this test. One matching rail alone cannot establish the far corner.
    """
    if (
        not valid_photo(rgb, g)
        or not isinstance(p, Polygon)
        or p.is_empty
        or p.interiors
        or not p.is_valid
    ):
        return []
    xy = np.asarray(p.exterior.coords)[:-1]
    spans = np.roll(xy, -1, axis=0) - xy
    lens = np.linalg.norm(spans, axis=1)
    if lens.min() * g < 0.15:
        return []
    axes = spans / lens[:, None]
    flags = []
    for i, width in enumerate(lens):
        if not 2 <= width * g <= 12:
            continue
        j = (i + 1) % len(xy)
        # Look out from an end, never across an internal corner.
        if (
            min(lens[i - 1], lens[j]) < width * 1.5
            or axes[i - 1] @ axes[j] > -0.995
            or abs(axes[i] @ axes[j]) > 0.09
        ):
            continue
        direction = axes[i - 1] - axes[j]
        direction /= np.linalg.norm(direction)
        inside = round(1.5 / g)
        distance = np.arange(-inside, round(min(24 / g, 4 * width)) + 1)
        along = xy[i] + direction * distance[:, None]
        profiles = along[:, None, :] + np.linspace(0.08, 0.92, 21)[None, :, None] * spans[i]
        margin = round(0.6 / g)
        usable = np.all(
            (profiles >= margin) & (profiles < np.array(rgb.shape[1::-1]) - margin - 1),
            axis=(1, 2),
        )
        end = int(np.argmin(usable)) if not usable.all() else len(usable)
        if (end - inside) * g < 2.5:
            continue

        def sample(points):
            coords = np.rint(points).astype(int)
            return rgb[coords[..., 1], coords[..., 0]].astype(float)

        colors = sample(profiles[:end])
        ref = np.median(colors[:inside], axis=(0, 1))
        matching = (np.linalg.norm(colors - ref, axis=2) < 32).mean(axis=1)
        if np.median(matching[:inside]) < 0.80:
            continue
        stop = inside
        while stop < end and matching[stop] >= 0.75:
            stop += 1
        run = stop - inside - 1
        if run * g < 2:
            continue
        strip = Polygon([xy[i], xy[j], xy[j] + direction * run, xy[i] + direction * run])
        if not strip.is_valid or strip.intersection(p).area * g * g > 0.01:
            continue
        # At least one side of the strip must have a persistent parallel
        # return. Colour by itself would follow paving and matching façades.
        rails = []
        for corner in (xy[i], xy[j]):
            ray = corner + direction * np.arange(run + 1)[:, None]
            samples = ray[:, None, :] + axes[i] * np.arange(-margin, margin + 1)[None, :, None]
            if np.any((samples < 0) | (samples >= np.array(rgb.shape[1::-1]) - 1)):
                break
            ramp = sample(samples)
            edge = np.linalg.norm(ramp[:, 2:] - ramp[:, :-2], axis=2)
            rails.append(round(float(np.mean(edge.max(1) > 55)), 3))
        if len(rails) != 2 or max(rails) < 0.70:
            continue
        flags.append(
            dict(
                edge=i,
                continuousM=round(run * g, 2),
                sideFractions=rails,
                endsAtWindow=bool(stop == end),
                strip=list(map(list, strip.exterior.coords)),
                status="inspect continuation",
            )
        )
    return flags
