"""Look for illumination and texture continuity at a roof contact and past both ends."""

import numpy as np

from .roof_eave_layers import mag, sample, unit


def context(rgb, g, lines):
    x = np.asarray(lines, dtype=float)
    if not (
        np.isfinite(g)
        and g > 0
        and rgb.ndim == 3
        and rgb.shape[-1] == 3
        and rgb.dtype == np.uint8
        and x.ndim == 3
        and x.shape[1:] == (2, 2)
        and len(x)
        and np.isfinite(x).all()
    ):
        raise ValueError("Invalid seam inputs")
    d = x[:, 1] - x[:, 0]
    width = mag(d)
    if np.min(width) < 1e-5:
        raise ValueError("Collapsed contact")
    u = unit(d)
    v = u[:, ::-1] * [1, -1]
    flank = np.linspace(0.22, 1.32, 7)
    span = width[:, None] * g
    along = np.column_stack(
        [np.tile(-flank[::-1], (len(x), 1)), span * np.linspace(0.08, 0.92, 19), span + flank]
    )
    offsets = np.arange(-12, 13) * 0.12
    grid = (
        x[:, None, 0, None, :]
        + (
            u[:, None, None, :] * along[:, :, None, None]
            + v[:, None, None, :] * offsets[None, None, :, None]
        )
        / g
    )
    px = sample(rgb, grid)
    light = px.mean(-1)
    log = np.log(px + 0.035)
    chroma = log - log.mean(-1, keepdims=True)
    delta = light[:, :, :-4] - light[:, :, 4:]
    colour = mag(chroma[:, :, :-4] - chroma[:, :, 4:])
    texture = np.abs(np.diff(np.log(0.035 + light), axis=1))[:, 7:25]
    arrays = []
    for region in (slice(7, 26), slice(0, 7), slice(26, None)):
        curve = np.median(delta[:, region], axis=1)
        mid = curve[:, 8:13]
        vals = delta[:, region, 10]
        aligned = colour[:, region, 10]
        arrays.append(
            np.column_stack(
                [
                    mid.max(1),
                    mid.min(1),
                    curve.mean(1),
                    np.abs(curve).max(1),
                    (vals > 0.10).mean(1),
                    (vals < -0.10).mean(1),
                    vals.std(1),
                    aligned.mean(1),
                    aligned.std(1),
                    (np.abs(vals) / (aligned + 0.08)).mean(1),
                ]
            )
        )
    centre, a, b = arrays
    broad = light[:, 7:26]
    before = broad[:, :, :9]
    after = broad[:, :, -9:]
    la, lb = before.mean(2), after.mean(2)
    c = mag(chroma[:, 7:26, :9].mean(2) - chroma[:, 7:26, -9:].mean(2))
    ld, rd = texture[:, :, :9].mean(2), texture[:, :, -9:].mean(2)
    dist = np.abs(la - lb)

    def corr(x, y):
        left = x - x.mean(1, keepdims=True)
        r = y - y.mean(1, keepdims=True)
        return (left * r).sum(1) / (mag(left) * mag(r) + 1e-5)

    return np.column_stack(
        [
            centre,
            np.minimum(a, b),
            np.maximum(a, b),
            np.minimum(abs(a - centre), abs(b - centre)),
            np.maximum(abs(a - centre), abs(b - centre)),
            c.mean(1),
            c.std(1),
            dist.mean(1),
            dist.std(1),
            (dist / (c + 0.04)).mean(1),
            corr(la, lb),
            corr(ld, rd),
            np.abs(ld - rd).mean(1),
            (before < 0.16).mean((1, 2)),
            (after < 0.16).mean((1, 2)),
            np.mean((grid < 0) | (grid >= np.asarray(rgb.shape[1::-1]) - 1), axis=(1, 2, 3)),
        ]
    ).astype("f4")
