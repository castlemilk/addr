"""Localise the shared-wall crossing and finite ridge ends in a common roof-aligned frame."""

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from shapely.affinity import scale
from torch import nn
from torch.nn import functional as F

from . import boundary_ridges as base

OUT = Path("docs/mooroolbark-residential/vicmap-joined-gables")
H, W = 96, 144


def metric(shape, g):
    p = scale(shape, xfact=g, yfact=g, origin=(0, 0))
    v = np.asarray(p.exterior.coords)
    return SimpleNamespace(roof=p, edges=np.stack([v[:-1], v[1:]], axis=1))


@dataclass
class View:
    x: np.ndarray
    origin: np.ndarray
    basis: np.ndarray
    resolution: float
    walls: list
    near: object
    far: object
    shift: tuple

    def project(self, p):
        return (np.asarray(p) - self.origin) @ self.basis.T / self.resolution

    def ground(self, p):
        return (np.asarray(p) * self.resolution) @ self.basis + self.origin


def view(image, shell, peer, g, other=None):
    a, b = metric(shell, g), metric(peer, g)
    walls = base.shared_edges(a, b)
    if not walls:
        return None
    _, _, u = walls[0]
    basis = np.stack([u, base.normal(u)])
    pts = np.concatenate([np.asarray(s.roof.exterior.coords) for s in (a, b)]) @ basis.T
    low, high = pts.min(0), pts.max(0)
    res = max(0.14, *((high - low) / [W - 12, H - 12]))
    origin = ((low + high) / 2 - np.array([(W - 1) / 2, (H - 1) / 2]) * res) @ basis
    f = View(None, origin, basis, res, walls, a, b, (0.0, 0.0))
    yy, xx = np.indices((H, W), dtype="float32")
    xy = (f.ground(np.stack([xx, yy], axis=-1)) / g).astype("float32")

    def sample(im):
        return cv2.remap(
            np.asarray(im.convert("RGB")),
            xy[:, :, 0],
            xy[:, :, 1],
            cv2.INTER_AREA,
            borderMode=cv2.BORDER_REPLICATE,
        )

    photo = sample(image)
    masks = []
    for s in (a, b):
        mask = np.zeros((H, W), "uint8")
        for ring, value in ((s.roof.exterior, 1), *((hole, 0) for hole in s.roof.interiors)):
            cv2.fillPoly(mask, [np.rint(f.project(ring.coords)).astype("int32")], value)
        masks.append(mask)
    inside = np.maximum(*masks)
    second = photo
    if other is not None:
        raw = sample(other)

        def gradient(rgb):
            v = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("float32") / 255
            dx = cv2.Sobel(v, cv2.CV_32F, 1, 0)
            dy = cv2.Sobel(v, cv2.CV_32F, 0, 1)
            return cv2.GaussianBlur(cv2.magnitude(dx, dy), (3, 3), 0)

        p = gradient(photo)
        q = gradient(raw)
        valid = cv2.erode(inside, np.ones((3, 3), "uint8")).astype(bool)
        dy, dx = np.nonzero(valid[6:-6, 6:-6])
        dy += 6
        dx += 6
        if len(dy) > 36:
            left = p[dy, dx]
            left = left - left.mean()
            rad = min(5, max(2, round(1.3 / res)))
            scores = []
            for j in range(-rad, rad + 1):
                for i in range(-rad, rad + 1):
                    right = q[dy + j, dx + i]
                    right = right - right.mean()
                    corr = (left @ right) / max(0.001, np.linalg.norm(left) * np.linalg.norm(right))
                    scores.append((corr - 0.004 * np.hypot(i, j), i, j))
            peak, i, j = max(scores)
            if peak > 0.16:
                second = cv2.remap(
                    raw, xx + i, yy + j, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
                f.shift = (float(i * res), float(j * res))
            else:
                second = raw
        else:
            second = raw
    seam = np.ones((H, W), "uint8")
    for start, stop, _ in walls:
        p = np.rint(f.project([start, stop])).astype("int32")
        cv2.line(seam, p[0], p[1], 0, 1)
    seam = np.exp(-0.5 * (cv2.distanceTransform(seam, cv2.DIST_L2, 5) * res / 0.38) ** 2)
    distance = cv2.distanceTransform(inside, cv2.DIST_L2, 5) * res
    # Midpoints of uninterrupted spans are a soft equal-pitch gable hypothesis.
    center = np.ones((H, W), "uint8")
    for i in range(W):
        changes = np.flatnonzero(np.diff(np.r_[0, inside[:, i], 0].astype("int16")))
        for lo, hi in zip(changes[::2], changes[1::2], strict=True):
            if (hi - lo) * res >= 2:
                center[(lo + hi - 1) // 2, i] = 0
    medial = (
        np.exp(-0.5 * (cv2.distanceTransform(center, cv2.DIST_L2, 5) * res / 0.46) ** 2) * inside
    )
    f.x = np.concatenate(
        [
            photo.transpose(2, 0, 1) / 127.5 - 1,
            second.transpose(2, 0, 1) / 127.5 - 1,
            np.stack([*masks, seam, np.clip(distance / 6, 0, 1), medial]),
        ]
    ).astype("float32")
    return f


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.GroupNorm(4, b),
        nn.SiLU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.GroupNorm(4, b),
        nn.SiLU(),
    )


class GableField(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = block(11, 16)
        self.b = block(16, 24)
        self.c = block(24, 32)
        self.d = block(32, 48)
        self.cup = block(80, 32)
        self.bup = block(56, 24)
        self.aup = block(40, 16)
        self.maps = nn.Conv2d(16, 4, 1)
        self.exists = nn.Sequential(
            nn.Linear(48 * 3, 40), nn.SiLU(), nn.Dropout(0.12), nn.Linear(40, 1)
        )

    def forward(self, x):
        a = self.a(x)
        b = self.b(F.max_pool2d(a, 2))
        c = self.c(F.max_pool2d(b, 2))
        d = self.d(F.max_pool2d(c, 2))

        def join(v, w, net):
            return net(
                torch.cat(
                    [F.interpolate(v, size=w.shape[-2:], mode="bilinear", align_corners=False), w],
                    1,
                )
            )

        out = join(join(join(d, c, self.cup), b, self.bup), a, self.aup)
        seam = F.max_pool2d(x[:, 8:9], 8)
        pooled = torch.cat(
            [
                d.amax((2, 3)),
                d.mean((2, 3)),
                (d * seam).sum((2, 3)) / seam.sum((2, 3)).clamp_min(1),
            ],
            1,
        )
        return self.maps(out), self.exists(pooled).flatten()


@lru_cache(maxsize=1)
def trained():
    file = OUT / "gable-field.npz"
    if (
        hashlib.sha256(file.read_bytes()).hexdigest()
        != json.loads((OUT / "field.json").read_bytes())["sha256"]
    ):
        raise ValueError("Changed joined-roof field")
    net = GableField()
    with np.load(file, allow_pickle=False) as ar:
        net.load_state_dict({k: torch.from_numpy(ar[k]) for k in ar.files})
    return net.eval()


def predict(f):
    with torch.inference_mode():
        # Reverse the building order as well as the image axes for the second vote.
        x = torch.from_numpy(f.x[None])
        mirror = x.flip((2, 3)).clone()
        mirror[:, [6, 7]] = mirror[:, [7, 6]]
        h, p = trained()(torch.cat([x, mirror]))
        h = h.sigmoid()
        p = p.sigmoid()
        return ((h[0] + h[1].flip((1, 2))) * 0.5).numpy(), float(p.mean())
