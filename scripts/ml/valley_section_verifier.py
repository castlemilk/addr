"""Read the photographic cross-section and both terminations of a proposed valley."""

import cv2
import numpy as np
from scipy.special import expit

from .direct_valley_inference import session

HEIGHT, WIDTH = 24, 36
T = np.linspace(-0.5, 0.5, WIDTH)
S = np.linspace(-1, 1, HEIGHT)


def patches(chip, lines, gm):
    lines = np.asarray(lines, dtype=np.float32).reshape(-1, 2, 2)
    if not len(lines):
        return np.empty((0, HEIGHT, WIDTH, 8), np.uint8)
    delta = lines[:, 1] - lines[:, 0]
    lengths = np.linalg.norm(delta, axis=1).clip(0.02)
    u = delta / lengths[:, None]
    normal = np.stack([-u[:, 1], u[:, 0]], axis=1)
    center = lines.mean(axis=1)
    # Near window resolves the seam. Wide window includes both sides of the roof step
    # and pixels beyond both apparent ends, even for a short branch.
    views = []
    for flank, extra in ((1.15, 0.65), (3.75, 2.5)):
        span = T[None, :] * (lengths[:, None] + 2 * extra / gm)
        pos = (
            center[:, None, None]
            + u[:, None, None] * span[:, None, :, None]
            + normal[:, None, None] * (S[None, :, None, None] * flank / gm)
        )
        xy = pos.astype(np.float32).reshape(-1, WIDTH, 2)
        pieces = [
            cv2.remap(chip, part, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            for part in np.array_split(xy, max(1, (len(xy) + 29999) // 30000))
        ]
        views.append(np.concatenate(pieces).reshape(len(lines), HEIGHT, WIDTH, 4))
    return np.concatenate(views, axis=3)


def probabilities(chip, lines, gm, weights):
    z = patches(chip, lines, gm)
    if not len(z):
        return np.empty((0, 2))
    model = session(weights)
    predictions = []
    for block in np.array_split(z, max(1, (len(z) + 95) // 96)):
        views = [block, block[:, :, ::-1], block[:, ::-1], block[:, ::-1, ::-1]]
        batch = np.ascontiguousarray(np.concatenate(views).transpose(0, 3, 1, 2), np.float32) / 255
        pred = model.run(["quality"], {"section": batch})[0].reshape(4, len(block), 2).mean(0)
        predictions.append(expit(pred))
    return np.concatenate(predictions)
