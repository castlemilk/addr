"""Local replacements of ordered eave chains in the original native image frame."""

import cv2
import numpy as np

from .roof_corner_anchors import spans


def magnitude(v):
    return np.sqrt(np.sum(v * v, axis=-1))


def profile(frame, ab, g):
    """Both ends of a proposed segment have to separate roof from background.
    Pool independently near each end, along the interior and beyond each corner.
    """
    x = np.asarray(ab, dtype=np.float32)
    a, b = x[:, 0], x[:, 1]
    d = magnitude(b - a).clip(0.001)
    t = (b - a) / d[:, None]
    n = t[:, ::-1] * [1, -1]
    along = np.column_stack(
        [
            -np.full(len(x), 0.48 / g),
            -np.full(len(x), 0.20 / g),
            d[:, None] * np.linspace(0.045, 0.955, 13),
            d + 0.20 / g,
            d + 0.48 / g,
        ]
    )
    base = a[:, None, :] + along[:, :, None] * t[:, None, :]
    step = np.array([-0.92, -0.48, -0.185, 0.185, 0.48, 0.92]) / g
    pts = (base[:, None] + n[:, None, None] * step[None, :, None, None]).astype("f")
    raw = cv2.remap(
        frame, pts.reshape(-1, 17, 2), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).reshape(len(x), 6, 17, 4)
    core = raw[:, :, 2:-2]
    out = []
    for i in (0, 1, 2):
        diff = raw[:, i, :, :3] - raw[:, 5 - i, :, :3]
        change = magnitude(diff)
        v = change[:, 2:-2]
        first = v[:, :4].mean(1)
        last = v[:, -4:].mean(1)
        outside = change[:, [0, 1, -2, -1]].mean(1)
        align = magnitude(diff[:, 2:-2].mean(1))
        out.extend(
            [
                v.mean(1),
                v.std(1),
                np.minimum(first, last),
                np.maximum(first, last),
                v[:, 4:-4].mean(1),
                align,
                align / (1 + v.mean(1)),
                v.mean(1) - outside,
                (v > 12).mean(1),
                diff[:, 2:-2, 0].mean(1),
            ]
        )
    for i, j in ((2, 1), (3, 4), (1, 0), (4, 5)):
        a = core[:, i]
        out.extend(
            [
                a[:, :, 0].mean(1),
                a[:, :, 0].std(1),
                a[:, :, 3].mean(1),
                magnitude(a[:, :, :3] - core[:, j, :, :3]).mean(1),
                magnitude(np.diff(a[:, :, :3], axis=1)).mean(1),
            ]
        )
    centre = magnitude(core[:, 2, :, :3] - core[:, 3, :, :3])
    beyond = np.maximum(
        magnitude(core[:, 1, :, :3] - core[:, 2, :, :3]),
        magnitude(core[:, 3, :, :3] - core[:, 4, :, :3]),
    )
    out.extend([(centre > beyond).mean(1), (centre - beyond).mean(1)])
    return np.stack(out, axis=1)


def features(frame, ab, g):
    return np.concatenate([profile(frame, ab[i : i + 1200], g) for i in range(0, len(ab), 1200)])


def training_lines(p, frame, g, rng):
    v, t, n, d = spans(p)
    use = d * g > 0.85
    a, t, n, d = [val[use] for val in (v, t, n, d)]
    m = len(d)
    ab = np.stack([a, a + d[:, None] * t], axis=1)
    # Local endpoint motion, rigid translations and cases with just one bad end.
    offsets = rng.uniform(-1.95, 1.95, (m, 44, 2))
    offsets[:, :8] = rng.normal(0, 0.105, (m, 8, 2))
    offsets[:, 8:17, 1] = offsets[:, 8:17, 0]
    offsets[:, 17:28, 0] = 0.0
    offsets[:, 28:38] *= 0.43
    offsets[:, 0] = 0.0
    slide = np.clip(
        rng.normal(0, 0.32, offsets.shape),
        -0.21 * d[:, None, None] * g,
        0.21 * d[:, None, None] * g,
    )
    slide[:, 0] = 0.0
    loc = (
        ab[:, None]
        + (offsets[..., None] * n[:, None, None, :] + slide[..., None] * t[:, None, None, :]) / g
    )
    qual = np.exp(-0.5 * (np.abs(offsets).max(axis=2) / 0.245) ** 2)
    return features(frame, loc.reshape(-1, 2, 2), g), qual.ravel()
