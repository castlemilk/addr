"""Learn roof-crease pixels, their orientation and their endpoints on a native aerial."""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

KINDS = ("ridge", "hip", "valley")
SIDE = 160


def view(photo, roof, g):
    # A common ground scale gives a short dormer and a long ridge different widths in context.
    box = np.asarray(roof.bounds, float).reshape(2, 2)
    mid = box.mean(0)
    scale = min(g / 0.19, (SIDE - 18) / max(1.0, (box[1] - box[0]).max()))
    origin = mid - (SIDE - 1) / (2 * scale)
    xy = np.indices((SIDE, SIDE), dtype="float32")[::-1].transpose(1, 2, 0) / scale + origin
    rgb = cv2.remap(
        np.asarray(photo.convert("RGB")),
        xy[:, :, 0].astype("float32"),
        xy[:, :, 1].astype("float32"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    mask = np.zeros((SIDE, SIDE), "uint8")
    for ring, v in [(roof.exterior, 1), *((r, 0) for r in roof.interiors)]:
        cv2.fillPoly(mask, [np.rint((np.asarray(ring.coords) - origin) * scale).astype("int32")], v)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("float32") / 255
    valid = mask.astype(bool)
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5) * g / scale
    outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5) * g / scale
    y = lab[:, :, 0]
    norm = np.maximum(np.std(y[valid]) if valid.any() else 0.1, 0.075)
    centre = np.median(y[valid]) if valid.any() else 0.5
    hp = y - cv2.GaussianBlur(y, (0, 0), 1.6)
    broad = y - cv2.GaussianBlur(y, (0, 0), 5.5)
    chan = [
        (y - centre) / norm,
        (lab[:, :, 1] - 0.5) * 9,
        (lab[:, :, 2] - 0.5) * 9,
        hp / norm,
        broad / norm,
        np.clip((inside - outside) / 3, -1, 1),
    ]
    return dict(
        x=np.stack(chan).clip(-4, 4).astype("float32"), origin=origin, scale=scale, mask=mask, g=g
    )


def targets(frame, marks, complete):
    s = SIDE
    shape = (s, s)
    raw = np.zeros((4, s, s), "uint8")
    comp = np.zeros((2, s, s), "float32")
    for m in marks:
        if m["kind"] not in (*KINDS, "none"):
            continue
        points = np.rint((np.asarray(m["points"]) - frame["origin"]) * frame["scale"]).astype(
            "int32"
        )
        idx = 3 if m["kind"] == "none" else KINDS.index(m["kind"])
        segment = np.zeros(shape, "uint8")
        cv2.polylines(segment, [points], False, 1, 1)
        raw[idx] |= segment
        if idx < 3:
            d = points[-1] - points[0]
            length = np.linalg.norm(d)
            if length < 0.5:
                continue
            a, b = d / length
            comp[:, segment.astype(bool)] = np.array([a * a - b * b, 2 * a * b])[:, None]

    def field(mask, sigma):
        if not mask.any():
            return np.zeros(shape, "float32")
        d = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5) * frame["g"] / frame["scale"]
        return np.exp(-0.5 * (d / sigma) ** 2).astype("float32")

    heat = np.stack([field(i, 0.26) for i in raw[:3]])
    ends = np.zeros(shape, "uint8")
    for m in marks:
        if m["kind"] not in KINDS:
            continue
        for p in (m["points"][0], m["points"][-1]):
            q = np.rint((np.asarray(p) - frame["origin"]) * frame["scale"]).astype(int)
            if (q >= 0).all() and (q < s).all():
                ends[q[1], q[0]] = 1
    junction = field(ends, 0.36)
    pos = raw[:3].max(0)
    band = field(pos, 0.37)
    neg = field(raw[3], 0.38)
    supervised = (
        np.ones(shape, "float32")
        if complete
        else np.maximum(np.maximum(band, neg), 0.12 * (1 - frame["mask"]))
    )
    # Match tangent direction modulo 180 degrees. Blended crossings have less orientation weight.
    ori = np.stack([cv2.GaussianBlur(p, (0, 0), 0.95) for p in comp])
    ori /= np.maximum(np.linalg.norm(ori, axis=0), 1e-6)
    return np.concatenate([heat, junction[None], ori, supervised[None], band[None]]).astype(
        "float32"
    )


def block(a, b, dilation=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=dilation, dilation=dilation, bias=False),
        nn.GroupNorm(4, b),
        nn.SiLU(inplace=True),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.GroupNorm(4, b),
        nn.SiLU(inplace=True),
    )


class FoldField(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine = block(6, 12)
        self.mid = block(12, 24)
        self.low = block(24, 32)
        self.context = block(32, 32, 2)
        self.join = block(56, 24)
        self.end = block(36, 16)
        self.head = nn.Conv2d(16, 6, 1)

    def forward(self, x):
        a = self.fine(x)
        b = self.mid(F.avg_pool2d(a, 2))
        c = self.low(F.avg_pool2d(b, 2))
        c = self.context(c) + c
        d = self.join(
            torch.cat(
                (F.interpolate(c, scale_factor=2, mode="bilinear", align_corners=False), b), 1
            )
        )
        return self.head(
            self.end(
                torch.cat(
                    (F.interpolate(d, scale_factor=2, mode="bilinear", align_corners=False), a), 1
                )
            )
        )


def augment(x, y, rng):
    k = int(rng.integers(4))
    x = np.rot90(x, k, axes=(-2, -1)).copy()
    y = np.rot90(y, k, axes=(-2, -1)).copy()
    if k % 2:
        y[4:6] *= -1
    if rng.random() < 0.5:
        x = x[:, :, ::-1].copy()
        y = y[:, :, ::-1].copy()
        y[5] *= -1
    contrast = rng.uniform(0.72, 1.26)
    x[[0, 3, 4]] *= contrast
    x[0] += rng.uniform(-0.28, 0.28)
    x[1:3] *= rng.uniform(0.7, 1.3)
    return x, y


def loss(yhat, t):
    y = t[:, :4]
    mask = t[:, 6:7]
    w = mask * (1 + 6 * y)
    # Balance the scarce valley and endpoint signals while retaining fully surveyed background.
    weights = y.new_tensor([1.0, 1.0, 1.35, 0.65])[None, :, None, None]
    pixel = (
        F.binary_cross_entropy_with_logits(yhat[:, :4], y, reduction="none") * w * weights
    ).sum() / (w * weights).sum().clamp_min(1)
    orient = F.normalize(yhat[:, 4:6], dim=1)
    orient_w = t[:, 7:8] ** 2
    ang = (
        (1 - (orient * t[:, 4:6]).sum(dim=1, keepdim=True)) * orient_w
    ).sum() / orient_w.sum().clamp_min(1)
    p = torch.sigmoid(yhat[:, :4]) * mask
    dice = (2 * (p * y).sum((0, 2, 3)) + 1) / ((p + mask * y).sum((0, 2, 3)) + 1)
    return pixel + 0.21 * ang + 0.35 * (1 - dice.mean())


def infer(network, frames, device):
    with torch.inference_mode():
        data = torch.as_tensor(np.stack([f["x"] for f in frames]), device=device)
        output = network(data)
        return (
            torch.cat((output[:, :4].sigmoid(), F.normalize(output[:, 4:6], dim=1)), 1)
            .cpu()
            .numpy()
        )
