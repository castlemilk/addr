"""Find the drainage seam between consecutive parallel photographed crest candidates."""

import numpy as np
from shapely import covers, linestrings
from shapely.affinity import scale

from .roof_terrace_evidence import RoofImage


def observe(photo, roof, g, bay, features):
    if not len(bay):
        return np.empty((0, 2, 2)), np.empty((0, 0), np.float32)
    from .first_valley_junctions import nearest_rim

    centres = features[:, -6] == 0.0
    b = bay[centres]
    f = features[centres]
    candidates = []
    endpoints = []
    context = []
    for n in np.unique(f[:, 2:4], axis=0):
        axis = (f[:, 2:4] @ n) > 0.996
        for sign in (-1, 1):
            ix = np.flatnonzero(axis & (np.sign(f[:, 10]) == sign))
            if len(ix) < 3:
                continue
            offset = b[ix].mean(axis=1) @ n
            order = np.argsort(offset)
            ix = ix[order]
            offset = offset[order]
            widths = np.diff(offset)
            typical = np.median(widths)
            for j, (left, right) in enumerate(zip(ix[:-1], ix[1:], strict=True)):
                width = widths[j]
                if not 2 <= width <= 22 or width > 2.3 * typical:
                    continue
                if min(f[left, 0], f[right, 0]) < 0.63 * max(f[left, 0], f[right, 0]):
                    continue
                # A symmetric double pitch drains near halfway. Measure displaced
                # photographed seams as well on a pair whose two pitches differ.
                for fraction in (0.36, 0.43, 0.5, 0.57, 0.64):
                    p = b[left] * (1 - fraction) + b[right] * fraction
                    candidates.append(p)
                    endpoints.append((left, right))
                    context.append(
                        [
                            width,
                            typical,
                            width / (typical + 0.01),
                            len(ix),
                            fraction,
                            min(f[left, 0], f[right, 0]),
                            *n,
                            sign,
                            j / max(1, len(ix) - 2),
                            np.std(widths) / (typical + 0.01),
                        ]
                    )
    if not candidates:
        return np.empty((0, 2, 2)), np.empty((0, 0), np.float32)
    p = np.asarray(candidates)
    pairs = np.asarray(endpoints)
    meta = np.asarray(context)
    shape = scale(roof, xfact=g, yfact=g, origin=(0, 0))
    rim = np.concatenate(
        [
            np.stack([r.coords[:-1], r.coords[1:]], axis=1)
            for r in (shape.exterior, *shape.interiors)
        ]
    )
    foot, gap = nearest_rim(p.reshape(-1, 2), rim)
    p = foot.reshape(-1, 2, 2)
    ok = (gap.reshape(-1, 2).max(1) < 0.65) & covers(shape.buffer(0.001), linestrings(p))
    p, pairs, meta = p[ok], pairs[ok], meta[ok]
    if not len(p):
        return p, np.empty((0, 0), np.float32)
    view = RoofImage(photo, roof, g)
    rgb = view.sample(
        view.rgb,
        (p / g - view.origin) * view.scale,
        [-1.8, -0.8, -0.32, -0.14, 0, 0.14, 0.32, 0.8, 1.8],
        17,
    )
    gray = rgb @ np.array([0.299, 0.587, 0.114])
    columns = [meta]
    for i in range(4):
        A, B = gray[:, :, i], gray[:, :, -1 - i]
        d = B - A
        bottom = np.minimum(A, B) - gray[:, :, 4]
        median = np.median(d, axis=1)
        columns.extend(
            [
                np.column_stack(
                    (
                        median,
                        d.std(1),
                        np.mean(d > 0, axis=1),
                        np.median(bottom, axis=1),
                        np.mean(bottom > 3, axis=1),
                        median * meta[:, 6],
                        median * meta[:, 7],
                        median * meta[:, 8],
                    )
                )
            ]
        )
    # Physical crest candidates bound both sides of the trough. Compare the
    # optical signature of their caps to the centre and to one another.
    fields = [7, 8, 9, 10, 11, 12, 13, 17, 18, 22, 23, 25, 26, 31, 56, 57]
    left = f[pairs[:, 0]][:, fields]
    right = f[pairs[:, 1]][:, fields]
    columns.extend(
        [
            (left + right) / 2,
            abs(left - right),
            np.column_stack((np.median(gray[:, :, 4], axis=1), gray[:, :, 4].std(1))),
        ]
    )
    return p, np.column_stack(columns).astype(np.float32)
