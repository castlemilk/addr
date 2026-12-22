"""Estimate broad roof slope from each original roof crop independently of a proposed crossing."""

import json
from functools import lru_cache

import cv2
import numpy as np

from . import joined_gable_field as field
from . import ridge_selection as parent


def describe(image, shape, g):
    rim = np.asarray(shape.minimum_rotated_rectangle.exterior.coords)
    edges = np.diff(rim, axis=0)
    u = parent.base.unit(edges[np.argmax(np.linalg.norm(edges, axis=1))])
    if u[0] < 0 or (u[0] == 0 and u[1] < 0):
        u = -u
    basis = np.stack([u, parent.base.normal(u)])
    pos = np.asarray(shape.exterior.coords) @ basis.T
    low = pos.min(0)
    width = np.ptp(pos, axis=0)
    resolution = max(0.095 / g, *((width + 4) / [150, 100]))
    origin = (low - 2) * 1.0
    size = np.ceil((width + 5) / resolution).astype(int).clip(6, 180)
    yy, xx = np.indices((size[1], size[0]), dtype="float32")
    xy = ((np.stack([xx, yy], axis=-1) * resolution + origin) @ basis).astype("float32")
    raw = (
        cv2.remap(
            np.asarray(image.convert("RGB")),
            xy[:, :, 0],
            xy[:, :, 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype("float32")
        / 255
    )
    mask = np.zeros(raw.shape[:2], "uint8")
    for ring, v in ((shape.exterior, 1), *((h, 0) for h in shape.interiors)):
        p = np.rint((np.asarray(ring.coords) @ basis.T - origin) / resolution).astype("int32")
        cv2.fillPoly(mask, [p], v)
    valid = cv2.erode(mask, np.ones((3, 3), "uint8")).astype(bool)
    if valid.sum() < 5:
        valid = mask.astype(bool)
    if not valid.any():
        valid[:] = True
    rgb = raw[valid]
    light = raw.mean(2)
    luminance = light[valid]
    features = [
        shape.area * g * g,
        shape.length * g,
        shape.area / max(0.1, np.prod(width)),
        *(width * g),
        resolution * g,
    ]
    for pix in (*rgb.T, rgb.max(1) - rgb.min(1), luminance):
        features.extend(np.quantile(pix, [0.08, 0.25, 0.5, 0.75, 0.92]))
        features.extend([pix.std(), np.mean(abs(pix - np.median(pix)))])
    # Repeated tile courses and broad changes of brightness differ from gravel and isolated steps.
    for sigma_m in (0.12, 0.35, 0.85, 1.80):
        smooth = cv2.GaussianBlur(light, (0, 0), max(0.6, sigma_m / (resolution * g)))
        delta = abs(light - smooth)
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0) / 8
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1) / 8
        for values in (delta[valid], np.abs(gx[valid]), np.abs(gy[valid]), np.hypot(gx, gy)[valid]):
            features.extend([*np.quantile(values, [0.25, 0.50, 0.85, 0.96]), values.mean()])
        # Two dominant face colours tend to persist along most of a pitched roof.
        for axis in (0, 1):
            mask_sum = valid.sum(axis=axis)
            sums = (smooth * valid).sum(axis=axis)
            profile = sums[mask_sum > 2] / mask_sum[mask_sum > 2]
            features.extend(
                [
                    np.ptp(profile) if len(profile) else 0,
                    profile.std() if len(profile) else 0,
                    np.max(abs(np.diff(profile))) if len(profile) > 1 else 0,
                ]
            )
    return np.asarray(features, "float32")


@lru_cache(maxsize=1)
def weights():
    file = field.OUT / "flat-roof.npz"
    if (
        parent.base.base.core.parent.whole.sha(file)
        != json.loads((field.OUT / "flat-roof.json").read_bytes())["sha256"]
    ):
        raise ValueError("Flat-roof weights changed")
    with np.load(file, allow_pickle=False) as ar:
        return dict(ar)


def flat(image, shape, g):
    return float(parent.base.base.core.prob(weights(), describe(image, shape, g)[None])[0])


def agreement(image, second, a, b, g):
    a1, b1 = [flat(image, s, g) for s in (a, b)]
    if second is not None:
        a2, b2 = [flat(second, s, g) for s in (a, b)]
        a1, b1 = (a1 + a2) * 0.5, (b1 + b2) * 0.5
    return float(np.sqrt(a1 * b1))
