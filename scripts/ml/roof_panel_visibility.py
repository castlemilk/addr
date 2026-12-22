"""Estimate the fraction of a roof hidden by panel-like material in the registered aerial."""

import cv2
import numpy as np

from .roof_local_terraces import predict_head


def samples(reader):
    """Local spectral and texture evidence on a metric grid inside the supplied roof."""
    rgb = reader.rgb.astype(np.float32)

    def blur(values, metres):
        return cv2.GaussianBlur(values, (0, 0), max(0.65, metres / reader.g))

    stride = max(1, round(0.36 / reader.g))
    yy, xx = np.indices(reader.distance.shape)
    inside = (reader.distance > 0.30) & (xx % stride == 0) & (yy % stride == 0)
    planes = []
    gray = rgb.mean(axis=2)
    colours = [
        gray,
        rgb[:, :, 2] - rgb[:, :, 0],
        rgb[:, :, 1] - rgb[:, :, 0],
        rgb.max(axis=2) - rgb.min(axis=2),
    ]
    for v in colours:
        for size in (0.26, 0.70):
            avg = blur(v, size)
            planes.extend(
                [avg[inside], np.sqrt(np.maximum(0, blur(v * v, size) - avg * avg))[inside]]
            )
    # Distinguish coloured panel cells and regular specular edges from smooth dark membranes.
    dx = cv2.Sobel(blur(gray, 0.12), cv2.CV_32F, 1, 0) / 8
    dy = cv2.Sobel(blur(gray, 0.12), cv2.CV_32F, 0, 1) / 8
    energy = dx * dx + dy * dy
    theta = np.arctan2(dy, dx)
    for size in (0.40, 0.85):
        power = blur(energy, size)
        planes.append(np.sqrt(power)[inside])
        for harmonic in (2, 4):
            c = blur(energy * np.cos(harmonic * theta), size)
            s = blur(energy * np.sin(harmonic * theta), size)
            planes.append((np.hypot(c, s) / (power + 1))[inside])
        diff = gray - blur(gray, 0.34)
        for mask in (diff > 10, diff < -10, (rgb[:, :, 2] > rgb[:, :, 0]) & (gray < 105)):
            planes.append(blur(mask.astype(np.float32), size)[inside])
    return np.column_stack(planes), np.column_stack([xx[inside], yy[inside]])


def coverage(readers, weights, policy):
    fractions = []
    for reader in readers:
        x, _ = samples(reader)
        if len(x) < 10:
            fractions.append(0.0)
            continue
        likelihood = predict_head(x, weights, "panel")
        fractions.append(float(np.mean(likelihood >= policy["panelPixelMin"])))
    return fractions
