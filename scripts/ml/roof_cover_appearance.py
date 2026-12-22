"""Colour and context of a small roof. No cadastral, elevation or address inputs."""

import cv2
import numpy as np

from .roof_oblique_eaves import samples


def frames(rings):
    return np.stack([cv2.boxPoints(cv2.minAreaRect(np.asarray(q, "f4"))) for q in rings])


def describe(rgb, boxes, g):
    """Compare roof textures, transparency cues and approach surfaces on all four sides."""
    a, b, _, d = boxes.transpose(1, 0, 2)
    u, v = b - a, d - a
    size = np.sort(
        np.stack([np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1)], axis=1) * g, axis=1
    )
    small, large = size.T
    if small.min() <= 0 or not np.isfinite(boxes).all() or g <= 0:
        raise ValueError("Not a finite roof")
    t = np.linspace(0.09, 0.91, 15)
    points = (
        a[:, None, None]
        + u[:, None, None] * t[None, :, None, None]
        + v[:, None, None] * t[None, None, :, None]
    )
    c = samples(rgb, points).astype("f4")
    y = c.mean(axis=3)
    chroma = c / (c.sum(3, keepdims=True) + 8)
    k = y.mean((1, 2))
    # Repeat strength along the strongest axis vs a flat or patchy panel.
    noise = np.stack([np.abs(np.diff(y, axis=i)).mean((1, 2)) for i in (1, 2)], axis=1)
    periodic = np.stack([np.std(y.mean(i), 1) for i in (1, 2)], axis=1)
    shade = y < 55

    def green(x):
        return x[..., 1] - np.maximum(x[..., 0], x[..., 2]) > 6

    shift = np.roll(boxes, -1, axis=1) - boxes
    out = (boxes + shift / 2) - boxes.mean(1)[:, None]
    out /= np.linalg.norm(out, axis=-1, keepdims=True).clip(0.001)
    rim = boxes[:, :, None] + shift[:, :, None] * np.linspace(0.09, 0.91, 11)[None, None, :, None]
    profile = samples(
        rgb,
        rim[:, :, :, None]
        + out[:, :, None, None]
        * np.array([-0.4, -0.15, 0.15, 0.4, 0.8, 1.6, 2.4, 3])[None, None, None, :, None]
        / g,
    ).astype("f4")
    inner = profile[:, :, :, :2].mean(3)
    outer = profile[:, :, :, 4:]
    grey = outer.mean(-1)
    pave = (np.ptp(outer, axis=-1) < 26) & (grey > 98) & (grey < 222)
    smooth = np.abs(np.diff(grey, axis=2)) < 15
    drive = (smooth & pave[:, :, 1:, :] & pave[:, :, :-1, :]).mean((2, 3))
    delta = np.linalg.norm(inner - profile[:, :, :, 2:4].mean(3), axis=3)
    boundary = np.linalg.norm(profile[:, :, :, 0] - profile[:, :, :, 4], axis=3)
    values = [
        small,
        large,
        small * large,
        large / small,
        k,
        y.std((1, 2)),
        shade.mean((1, 2)),
        (y > 200).mean((1, 2)),
        green(c).mean((1, 2)),
        np.ptp(c, axis=-1).mean((1, 2)),
        chroma.std((1, 2)).sum(1),
        np.std(y, (1, 2)) / (grey.std((1, 2, 3)) + 2),
        np.min(noise, axis=1),
        np.max(noise, axis=1),
        np.min(periodic, axis=1),
        np.max(periodic, axis=1),
    ]
    for arr in (
        drive,
        (delta > 32).mean(2),
        boundary.mean(2),
        green(outer).mean((2, 3)),
        (grey < 60).mean((2, 3)),
        grey.std((2, 3)),
        np.abs(k[:, None] - grey.mean((2, 3))),
    ):
        values.extend(np.sort(arr, axis=1).T)
    return np.column_stack(values).astype("f4")
