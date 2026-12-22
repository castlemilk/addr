"""Optical appearance of one finite crest, independent of its cadastral boundary or detector votes."""

import numpy as np

from . import ridge_adjoining_roof as ridge


def describe(frame, paths):
    paths = np.asarray(paths)
    start, end = paths[:, 0], paths[:, 1]
    length = np.linalg.norm(end - start, axis=1)
    along = (end - start) / np.maximum(0.01, length[:, None])
    # An identical physical line must give the same descriptor in either direction.
    flip = (along[:, 0] < 0) | ((along[:, 0] == 0) & (along[:, 1] < 0))
    along[flip] *= -1
    center = (
        paths.mean(1)[:, None]
        + np.linspace(-0.40, 0.40, 17)[None, :, None] * length[:, None, None] * along[:, None]
    )
    across = np.stack([-along[:, 1], along[:, 0]], axis=1)
    offsets = np.array(
        [-3.2, -2.2, -1.45, -0.9, -0.55, -0.30, -0.15, 0, 0.15, 0.30, 0.55, 0.9, 1.45, 2.2, 3.2]
    )
    p = center[:, :, None] + offsets[None, None, :, None] * across[:, None, None]
    lum = np.log(0.07 + frame.at(frame.light, p))
    color = frame.colour(p)
    on = (frame.at(frame.mask, p) > 0.5) & (frame.at(frame.crown, p) < 0.45)
    fields = [abs(along[:, 0]), along[:, 0] * along[:, 1], on.mean((1, 2))]
    median = np.median(lum, axis=1)
    fields.extend(median.T)
    fields.extend(np.median(color[:, :, 2:13:2], axis=1).reshape(len(paths), -1).T)
    # A narrow one-sided cast shadow on a flat deck often recovers the same
    # brightness beyond the strip. A pair of pitched faces can differ throughout.
    for j in (0, 2, 4, 6):
        left = lum[:, :, j]
        right = lum[:, :, -1 - j]
        d = left - right
        dark = lum[:, :, 7] - (left + right) * 0.5
        fields.extend(
            [
                np.median(d, 1),
                np.quantile(d, 0.15, axis=1),
                np.quantile(d, 0.85, axis=1),
                np.median(dark, 1),
                np.std(dark, 1),
                on[:, :, j].mean(1),
                on[:, :, -1 - j].mean(1),
            ]
        )
    for a, b in ((1, 5), (5, 10), (10, 14)):
        strip = lum[:, :, a:b]
        fields.extend(
            [
                np.median(abs(np.diff(strip, axis=2)), axis=(1, 2)),
                np.median(abs(np.diff(strip, axis=1)), axis=(1, 2)),
                np.std(strip, axis=(1, 2)),
                np.quantile(strip, 0.16, axis=(1, 2)),
            ]
        )
    return np.column_stack(fields)


def probability(weights, features):
    return ridge.base.core.prob(weights, features)
