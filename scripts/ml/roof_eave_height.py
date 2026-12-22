"""Evidence on both sides of a proposed step. The input is an unmodified colour photo."""

import numpy as np
from scipy.special import expit

from .roof_interior_valleys import logits
from .roof_level_support import mag, sample
from .roof_missing_wings import unit

# The across vector always points away from the known roof into the proposed section.
DISTANCE = np.array([0.16, 0.30, 0.50, 0.76, 1.05, 1.42, 1.9])


def rays(edges, g):
    d = edges[:, 1] - edges[:, 0]
    v = unit(d)[:, ::-1] * [1, -1]
    pts = edges[:, 0, None, :] + d[:, None, :] * np.linspace(0.075, 0.925, 19)[None, :, None]
    return pts, v / g


def signals(rgb, edges, g):
    edges = np.array(edges)
    pts, v = rays(edges, g)
    z = sample(
        rgb,
        pts[:, :, None, :]
        + v[:, None, None, :] * np.r_[-DISTANCE[::-1], 0.0, DISTANCE][None, None, :, None],
    )
    dark = z.mean(-1)
    inside = z[:, :, :7][:, :, ::-1]
    outside = z[:, :, 8:]
    mid = z[:, :, 7]

    # Multiplicative shade is more stable in log chromaticity. Retain intensity for
    # the difference between a dark surface and a thin shadow that ends after a seam.
    def hue(x):
        t = np.log(x + 0.05)
        return t - t.mean(axis=-1, keepdims=True)

    delta = outside - inside
    lum = delta.mean(-1)
    color = mag(hue(outside) - hue(inside))
    depth = np.minimum(
        inside[:, :, 2:5].mean((2, 3)), outside[:, :, 2:5].mean((2, 3))
    ) - mid.mean(2)
    scale = mag(z[:, :, 2:] - z[:, :, :-2])
    edge = scale[:, :, 5:8].max(2)
    jumps = mag(delta)
    green = z[:, :, 9:, 1] - np.maximum(z[:, :, 9:, 0], z[:, :, 9:, 2])
    channels = np.stack(
        [
            edge,
            depth,
            scale.max(2) - edge,
            lum[:, :, 2],
            lum[:, :, 4],
            color[:, :, 3],
            jumps[:, :, 2],
            jumps[:, :, 5],
            dark[:, :, 8:11].mean(2),
            dark[:, :, 11:].mean(2),
            dark[:, :, :5].mean(2),
            dark[:, :, 6:9].min(2),
            green.mean(2),
            green.max(2),
            dark[:, :, 9:].max(2) - dark[:, :, 9:].min(2),
        ],
        axis=-1,
    )
    left, right = channels[:, :6].mean(1), channels[:, -6:].mean(1)
    parts = [
        lum.mean(1),
        abs(lum).mean(1),
        lum.std(1),
        color.mean(1),
        jumps.mean(1),
        np.minimum(left, right),
        np.maximum(left, right),
        channels.mean(1),
        channels.std(1),
        (edge > 0.18).mean(1),
        (green > 0.026).mean((1, 2)),
        (dark[:, :, 9:] < 0.14).mean((1, 2)),
    ]
    for side in [inside, outside]:
        mean = side.mean(1)
        parts.extend(
            [
                mean.mean(1),
                mean.std(1),
                side.std(1).mean(1),
                hue(side).std(1).mean(1),
                mag(side[:, :, 0] - side[:, :, -1]).mean(1),
                side.mean(3).mean(1),
            ]
        )
    return np.column_stack(parts).astype("f4")


def probabilities(x, heads):
    return np.column_stack([expit(logits(x, heads[name])) for name in ("step", "rim", "inside")])
