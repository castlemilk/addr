"""Directed evidence along the normal to an eave. RGB only, metres at native resolution."""

import cv2
import numpy as np

from .roof_eave_pixels import norm, sections, tangent


def features(image, g, p, n):
    # Pool across the seam to distinguish fascia, a shaded wall, a continuation and open ground.
    near = sections(image, g, p, n)
    u = tangent(n)
    dst = np.array([-2.55, -1.74, -0.91, -0.45, -0.17, 0.17, 0.45, 0.91, 1.74, 2.55], dtype="f4")
    t = np.array([-0.82, -0.34, 0.0, 0.34, 0.82], dtype="f4")
    xy = (
        p[:, None, None]
        + (
            dst[None, :, None, None] * n[:, None, None]
            + t[None, None, :, None] * u[:, None, None]
        )
        / g
    )
    c = (
        cv2.remap(
            image,
            xy.reshape(-1, 50, 2).astype("f4"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        .astype("f4")
        .reshape(-1, 10, 5, 3)
    )
    mean = c.mean(2)
    lum = mean.mean(2)
    rgb = mean / (mean.sum(-1, keepdims=True) + 16)
    green = 2 * rgb[:, :, 1] - rgb[:, :, 0] - rgb[:, :, 2]
    texture = c.std(2).mean(2)
    both = np.column_stack([norm(rgb[:, i] - rgb[:, -1 - i]) for i in range(5)])
    return np.column_stack(
        [
            near,
            lum - lum[:, 1:3].mean(1, keepdims=True),
            both,
            green[:, [1, 3, 6, 8]],
            green[:, :5].max(1),
            green[:, 5:].max(1),
            texture[:, [1, 3, 6, 8]],
            lum[:, 4] - lum[:, 6],
            lum[:, 6] - lum[:, 8],
            lum[:, 4] - lum[:, 8],
            lum[:, 5:8].min(1) - lum[:, 8:].mean(1),
            lum[:, 5:].max(1) - lum[:, 5:].min(1),
        ]
    ).astype("f4")


def classify(models, rgb, g, points, normals):
    edge, level = models
    ans = []
    for i in range(0, len(points), 3072):
        v = features(rgb, g, points[i : i + 3072], normals[i : i + 3072])
        p = edge.predict_proba(v)[:, 1]
        step = level.predict_proba(v)[:, 1]
        ans.append(np.column_stack([p, step, v[:, 2], v[:, 0], v[:, 1]]))
    return np.vstack(ans)
