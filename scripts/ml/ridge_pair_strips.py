"""Score native image strips centred on both proposed halves of a crossing ridge."""

import json
from functools import lru_cache

import cv2
import numpy as np
import torch
from torch import nn

from . import ridge_choice_field as field


def strips(image, paths, g):
    image = np.asarray(image.convert("RGB"))
    offsets = np.linspace(-2.6, 2.6, 40, dtype="float32")
    result = []
    # Keep each request to OpenCV below its signed short bound.
    for group in np.array_split(paths, max(1, (len(paths) + 23) // 24)):
        maps = []
        for arm, p in enumerate(np.moveaxis(group, 1, 0)):
            delta = p[:, 1] - p[:, 0]
            length = np.maximum(0.15, np.linalg.norm(delta, axis=1))
            unit = delta / length[:, None]
            across = np.stack([-unit[:, 1], unit[:, 0]], axis=1)
            # The edge at which roofs meet sits at the middle of the image.
            # Four columns at each outer end show what is beyond the proposed stop.
            if arm == 0:
                stations = np.column_stack(
                    [
                        np.tile(np.linspace(-1.4, -0.35, 4), (len(p), 1)),
                        length[:, None] * np.linspace(0, 1, 28),
                    ]
                )
            else:
                stations = np.column_stack(
                    [
                        length[:, None] * np.linspace(0, 1, 28),
                        length[:, None] + np.linspace(0.35, 1.4, 4),
                    ]
                )
            maps.append(
                (
                    p[:, 0, None, None]
                    + stations[:, None, :, None] * unit[:, None, None]
                    + offsets[None, :, None, None] * across[:, None, None]
                )
                / g
            )
        xy = np.concatenate(maps, axis=2).astype("float32").reshape(-1, 64, 2)
        samples = cv2.remap(
            image, xy[:, :, 0], xy[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        result.append(samples.reshape(-1, 40, 64, 3))
    return np.concatenate(result)


class StripNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(4, 16, 5, padding=2, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 40, 3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(),
            nn.AvgPool2d((2, 4)),
        )
        self.decision = nn.Sequential(
            nn.Flatten(),
            nn.Linear(40 * 5 * 4, 72),
            nn.LayerNorm(72),
            nn.SiLU(),
            nn.Dropout(0.14),
            nn.Linear(72, 4),
        )

    def forward(self, rgb):
        x = rgb.permute(0, 3, 1, 2).float() / 255
        # Preserve broad colour and add the roof's own contrast-normalised luminance.
        light = x.mean(1, keepdim=True)
        z = (light - light.mean((2, 3), keepdim=True)) / light.std((2, 3), keepdim=True).clamp_min(
            0.055
        )
        return self.decision(self.features(torch.cat([(x - 0.45) * 2.6, z.clamp(-3, 3)], 1)))


@lru_cache(maxsize=1)
def trained():
    card = json.loads((field.OUT / "strips.json").read_bytes())
    file = field.OUT / "joined-strips.npz"
    import hashlib

    if hashlib.sha256(file.read_bytes()).hexdigest() != card["weights"]:
        raise ValueError("Native strip model changed")
    net = StripNetwork()
    with np.load(file, allow_pickle=False) as ar:
        net.load_state_dict({k: torch.from_numpy(ar[k]) for k in ar.files})
    return net.eval()


def read(image, paths, g):
    net = trained()
    raw = strips(image, paths, g)
    out = []
    with torch.inference_mode():
        for crops in np.array_split(raw, max(1, (len(raw) + 47) // 48)):
            x = torch.from_numpy(crops)
            normal = net(x).sigmoid()
            mirrored = net(x.flip((1, 2))).sigmoid()
            # A mirrored neighbour swaps the support fraction on each side.
            out.append(((normal + mirrored[:, [0, 1, 3, 2]]) * 0.5).numpy())
    return np.concatenate(out)


def shoulder_widths(shape, axes, g):
    """Read the distance to the first eave on each shoulder at five stations along the crest."""
    bounds = np.asarray(shape.bounds)
    lo = np.floor(bounds[:2]).astype(int) - 2
    hi = np.ceil(bounds[2:]).astype(int) + 3
    image = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), "uint8")
    for ring, val in ((shape.exterior, 1), *((h, 0) for h in shape.interiors)):
        cv2.fillPoly(image, [np.rint(np.asarray(ring.coords) - lo).astype("int32")], val)
    delta = axes[:, 1] - axes[:, 0]
    direction = delta / np.maximum(0.01, np.linalg.norm(delta, axis=1))[:, None]
    normal = np.stack([-direction[:, 1], direction[:, 0]], axis=1)
    center = axes[:, 0, None] + np.linspace(0.12, 0.88, 5)[None, :, None] * delta[:, None]
    spans = []
    for sign in (-1, 1):
        sample = (
            center[:, :, None]
            + sign * np.arange(0, 16.1, 0.33)[None, None, :, None] * normal[:, None, None]
        )
        xy = np.rint(sample / g - lo).astype(int)
        rows = np.clip(xy[:, :, :, 1], 0, image.shape[0] - 1)
        cols = np.clip(xy[:, :, :, 0], 0, image.shape[1] - 1)
        # Once the section leaves the polygon a second roof wing cannot restart it.
        spans.append((np.cumprod(image[rows, cols], axis=2).sum(2) - 0.5).clip(0) * 0.33)
    a, b = spans
    width = a + b
    skew = abs(a - b) / np.maximum(0.2, width)
    return np.column_stack(
        [width.mean(1), width.std(1), skew.mean(1), skew.min(1), skew.max(1), skew, width]
    )


def enrich(image, paths, g, shell, peer, x, group, context):
    native = read(image, paths, g)
    left = shoulder_widths(shell, paths[:, 0], g)
    right = shoulder_widths(peer, paths[:, 1], g)
    raw = np.column_stack([left, right, np.abs(left[:, :3] - right[:, :3]), native])
    family = []
    for i in range(len(context)):
        v = raw[group == i]
        family.append(np.r_[v.min(0), np.median(v, axis=0), v.max(0), v[np.argmax(v[:, -4])]])
    return np.column_stack([x, raw]).astype("float32"), np.column_stack(
        [context, np.asarray(family)]
    ).astype("float32")
