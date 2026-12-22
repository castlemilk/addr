"""Roof-specific decoder on two frozen SAM 3 pyramid maps and a noisy spatial prompt."""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SIZE = 144
CHANNELS = ("whole", "main", "attached", "eave", "convex", "return")


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.GroupNorm(4, b),
        nn.SiLU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.GroupNorm(4, b),
        nn.SiLU(),
    )


class RoofDecoder(nn.Module):
    def __init__(self, with_sam):
        super().__init__()
        self.with_sam = with_sam
        self.fine = block(5, 16)
        self.mid = block(16 + (32 if with_sam else 0), 32)
        self.deep = block(32, 48)
        self.bottom = block(48, 64)
        self.decode = block(112, 32)
        self.refine = block(64, 24)
        self.head = nn.Sequential(block(40, 16), nn.Conv2d(16, len(CHANNELS), 1))

    def forward(self, rgb, prompt, features=None):
        def pool(x):
            return F.avg_pool2d(x, 2)

        def up(x):
            return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        a = self.fine(torch.cat([rgb, prompt], 1))
        b = self.mid(torch.cat([pool(a), features], 1) if self.with_sam else pool(a))
        c = self.deep(pool(b))
        d = self.decode(torch.cat([c, up(self.bottom(pool(c)))], 1))
        h = self.refine(torch.cat([b, up(d)], 1))
        return self.head(torch.cat([a, up(h)], 1))


def spatial(mask):
    m = (mask > 0).astype("uint8")
    sd = cv2.distanceTransform(m, cv2.DIST_L2, 3) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
    return np.stack([m, np.clip(sd / 14, -1, 1)]).astype("f")


def pixels(xy, w, h):
    return (np.asarray(xy) + 0.5) * [SIZE / w, SIZE / h] - 0.5


def fill(p, w, h):
    m = np.zeros((SIZE, SIZE), "uint8")
    for path, val in [(p.exterior, 1)] + [(r, 0) for r in p.interiors]:
        pts = np.rint(pixels(path.coords, w, h) * 16).astype(np.int32)
        cv2.fillPoly(m, [pts], val, shift=4)
    return m


def project(raw, stats):
    maps = []
    for i, (mu, basis) in enumerate(stats):
        feat = raw[f"f{i}"].astype("f")
        if feat.shape != (256, 72 >> i, 72 >> i) or not np.isfinite(feat).all():
            raise ValueError("Incorrect SAM 3 feature grid")
        data = (feat.transpose(1, 2, 0) - mu) @ basis
        if i:
            data = cv2.resize(data, (72, 72))
        maps.append(data)
    return np.concatenate(maps, 2).transpose(2, 0, 1).clip(-5, 5).astype("f")


def objective(z, y):
    w = z.new_tensor([1, 1, 3, 4, 18, 18])[None, :, None, None]
    factor = z.new_tensor([1.0, 0.75, 0.45, 0.6, 0.5, 0.55])
    bce = F.binary_cross_entropy_with_logits(z, y, reduction="none", pos_weight=w).mean((0, 2, 3))
    q = z.sigmoid()
    dice = 1 - (2 * (q * y).sum((0, 2, 3)) + 2) / ((q + y).sum((0, 2, 3)) + 2)
    return ((bce + 0.48 * dice) * factor).sum()
