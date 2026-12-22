"""Conditional roof extent on a wide native aerial, independent of scene IDs or review labels."""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SIZE = 160


def window(rough, size=SIZE):
    ys, xs = np.where(rough > 0)
    if not len(xs):
        raise ValueError("Empty locator")
    mid = np.array([xs.min() + xs.max(), ys.min() + ys.max()]) * 0.5
    span = max(np.ptp(xs), np.ptp(ys), 48)
    scale = (size - 1) / (1.64 * span)
    return np.column_stack([np.eye(2) * scale, (size - 1) / 2 - scale * mid])


def warp(a, m, size=SIZE):
    return cv2.warpAffine(
        a, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )


def field(seed):
    d = cv2.distanceTransform(seed, cv2.DIST_L2, 3) - cv2.distanceTransform(
        1 - seed, cv2.DIST_L2, 3
    )
    return np.clip(d / 15.0, -1, 1)


def features(photo, rough):
    return (
        np.concatenate([(photo.astype("f4") - 116) / 65.0, field(rough)[:, :, None]], axis=2)
        .transpose(2, 0, 1)
        .copy()
    )


def conv(a, b, stride=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU(inplace=True)
    )


def stage(a, b, stride=1):
    return nn.Sequential(conv(a, b, stride), conv(b, b))


class Extent(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = stage(4, 12)
        self.down1 = stage(12, 24, 2)
        self.down2 = stage(24, 40, 2)
        self.down3 = stage(40, 64, 2)
        self.pool = nn.Sequential(stage(64, 96, 2), stage(96, 96))
        self.up3 = stage(160, 56)
        self.up2 = stage(96, 32)
        self.up1 = stage(56, 20)
        self.end = nn.Sequential(conv(32, 16), nn.Conv2d(16, 2, 1))

    def forward(self, x):
        def cat(a, b):
            return torch.cat(
                (F.interpolate(a, scale_factor=2, mode="bilinear", align_corners=False), b), 1
            )

        a = self.stem(x)
        b = self.down1(a)
        c = self.down2(b)
        d = self.down3(c)
        e = self.up3(cat(self.pool(d), d))
        f = self.up2(cat(e, c))
        g = self.up1(cat(f, b))
        return self.end(cat(g, a))


def loss(yhat, y):
    z, t = yhat[:, 0], y[:, 0]
    weight = 1 + 2.5 * (1 - y[:, 1].abs())
    mask = (F.binary_cross_entropy_with_logits(z, t, reduction="none") * weight).mean()
    p = z.sigmoid()
    dice = 1 - ((2 * (p * t).sum((-1, -2)) + 1) / ((p + t).sum((-1, -2)) + 1)).mean()
    distance = (yhat[:, 1].tanh() - y[:, 1]).abs().mean()
    return mask + dice + 0.45 * distance


def restore(probs, m, shape):
    return cv2.warpAffine(
        probs, cv2.invertAffineTransform(m), shape[:2][::-1], flags=cv2.INTER_LINEAR
    )
