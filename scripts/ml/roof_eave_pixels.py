"""Evidence for a physical eave at each normal section of a candidate. RGB input only."""

import cv2
import numpy as np


def norm(v):
    return np.linalg.norm(v, axis=-1)


def tangent(n):
    return np.stack((-n[:, 1], n[:, 0]), axis=1)


def sections(rgb, g, centres, n):
    # Dilate the view along the eave. One high-contrast pixel must not dominate a strip.
    lateral = np.array([-0.50, -0.25, 0, 0.25, 0.50], dtype="f4")
    depth = np.array(
        [-1.25, -0.75, -0.375, -0.1875, -0.0625, 0.0625, 0.1875, 0.375, 0.75, 1.25], dtype="f4"
    )
    uv = (
        centres[:, None, None, :]
        + (
            lateral[None, None, :, None] * tangent(n)[:, None, None, :]
            + depth[None, :, None, None] * n[:, None, None, :]
        )
        / g
    )
    patch = (
        cv2.remap(
            rgb,
            np.asarray(uv.reshape(-1, 50, 2), dtype="f4"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        .astype("f4")
        .reshape(-1, 10, 5, 3)
    )
    mean = patch.mean(2)
    gray = mean.mean(2)
    chroma = mean / (mean.sum(2, keepdims=True) + 20)
    delta = norm(np.diff(patch, axis=1))
    t = delta.mean(2)
    strength = delta[:, 4]
    features = [
        gray[:, 2],
        gray[:, 7],
        t[:, 4],
        strength.std(1),
        strength.min(1),
        strength.max(1),
        t[:, :3].mean(1),
        t[:, 6:].mean(1),
        t[:, 3],
        t[:, 5],
        t[:, 4] / (t.mean(1) + 2),
        np.std(patch[:, 2], axis=1).mean(1),
        np.std(patch[:, 7], axis=1).mean(1),
    ]
    for i, j in [(4, 5), (3, 6), (2, 7), (1, 8), (0, 9)]:
        features.extend(
            [
                norm(mean[:, i] - mean[:, j]),
                gray[:, i] - gray[:, j],
                norm(chroma[:, i] - chroma[:, j]),
            ]
        )
    for side in (slice(0, 5), slice(5, 10)):
        a = mean[:, side]
        excess = a[:, :, 1] - 0.5 * (a[:, :, 0] + a[:, :, 2])
        features.extend([a.std(1).mean(1), excess.max(1), excess.mean(1)])
    return np.array(features, dtype="f4").T.copy()


def sample_grid(rgb, g, xy, n, model):
    # Return a dense table at integer pixel centres. Any location can be read repeatedly.
    result = []
    for i in range(0, len(xy), 4096):
        vec = sections(rgb, g, xy[i : i + 4096], n[i : i + 4096])
        result.append(model.predict_proba(vec)[:, 1])
    return np.concatenate(result)
