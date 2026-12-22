"""Learn straight eave evidence jointly at both ends of a native-pixel strip."""

import numpy as np
import torch
from torch import nn

from .roof_corner_anchors import sample, spans

STEP = 0.10
R = 24
PAD = 8
N = 12
T = (np.arange(N, dtype=np.float32) + 0.5) / N
BINS = np.arange(-R, R + 1) * STEP


def strips(photo, latent, p, g, radius=R + PAD):
    """Preserve the order of all 12 stations. No averaging across the two ends."""
    if g <= 0 or not np.isfinite(g) or not p.is_valid or p.is_empty:
        raise ValueError("Bad geometry")
    h, w = photo.shape[:2]
    a, t, n, length = spans(p)
    normal = np.arange(-radius, radius + 1) * STEP / g
    pos = a[:, None] + t[:, None] * (length[:, None] * T)[..., None]
    xy = pos[:, :, None] + n[:, None, None] * normal[None, None, :, None]
    rgb = sample(photo.astype("f") / 127.5 - 1, xy)
    slope = np.gradient(rgb, axis=2)
    xy2 = (xy + 0.5) * [72 / w, 72 / h] - 0.5
    semantic = sample(np.moveaxis(latent, 0, -1), xy2)
    inside = (xy[..., 0] >= 0) & (xy[..., 0] <= w - 1) & (xy[..., 1] >= 0) & (xy[..., 1] <= h - 1)
    out = np.concatenate([rgb, slope * 3, abs(slope) * 3, inside[..., None], semantic], -1)
    return np.ascontiguousarray(out.transpose(0, 3, 1, 2), dtype=np.float32), length * g


def line_indices():
    """Linear interpolation for each pair of displacements on a straight line."""
    k = torch.arange(2 * R + 1)
    t = torch.tensor(T)[:, None, None]
    f = (1 - t) * k[None, :, None] + t * k[None, None, :]
    f = f.clamp(0, 2 * R)
    i = f.floor().long()
    w = f - i
    base = k.numel() * torch.arange(N)[:, None, None]
    return (base + i).flatten(), (base + (i + 1).clamp_max(2 * R)).flatten(), w.flatten()


class PairNet(nn.Module):
    def __init__(self, fusion=True):
        super().__init__()
        self.channels = 42 if fusion else 10
        self.layers = nn.Sequential(
            nn.Conv2d(self.channels, 20, 1),
            nn.GroupNorm(4, 20),
            nn.SiLU(),
            nn.Conv2d(20, 20, (3, 5), padding=(1, 0)),
            nn.SiLU(),
            nn.Conv2d(20, 16, (3, 5), padding=(1, 0)),
            nn.SiLU(),
            nn.Conv2d(16, 12, (3, 5), padding=(1, 0)),
            nn.SiLU(),
            nn.Conv2d(12, 1, (1, 5)),
        )
        for key, val in zip(("left", "right", "amount"), line_indices(), strict=True):
            self.register_buffer(key, val, persistent=False)

    def forward(self, x):
        scores = self.layers(x[:, : self.channels]).flatten(1)
        evidence = torch.lerp(
            scores.index_select(1, self.left), scores.index_select(1, self.right), self.amount
        )
        return evidence.reshape(len(x), N, 2 * R + 1, 2 * R + 1).sum(1) / np.sqrt(N)


def disturb(batch, ends):
    """Offset the sampled origin at each station. Targets are signed outward distances in bins."""
    t = torch.tensor(T)[None, :]
    displacement = ends[:, 0:1] * (1 - t) + ends[:, 1:2] * t
    k = batch.shape[-1] // 2
    window = k + torch.arange(-R - PAD, R + PAD + 1)[None, None, :] - displacement[..., None]
    i = window.floor().long()[:, None].expand(-1, batch.shape[1], -1, -1)
    return torch.lerp(
        batch.gather(3, i), batch.gather(3, i + 1), (window - window.floor())[:, None]
    )


def bank_loss(logits, ends):
    y = torch.arange(-R, R + 1)[None, None, :] - ends[:, :, None]
    soft = (-0.5 * (y / 1.35) ** 2).softmax(2)
    p = soft[:, 0, :, None] * soft[:, 1, None, :]
    return -(p.flatten(1) * logits.flatten(1).log_softmax(1)).sum(1)


def offsets(logits):
    top = logits.flatten(1).argmax(1)
    a, b = top // (2 * R + 1), top % (2 * R + 1)
    return torch.stack([a, b], 1) - R
