"""A shared image frame for eaves, level changes and both ends of a corner."""

import cv2
import numpy as np
import torch
from shapely.affinity import affine_transform
from torch import nn
from torch.nn import functional as F

from . import roof_whole_eaves as backbone
from .roof_extent_repairs import mask

SIZE = 144


def axis(p):
    d = np.diff(np.array(p.exterior.coords), axis=0)
    v = d[:, 0] + 1j * d[:, 1]
    z = np.sum(abs(v) ** 1.5 * np.exp(4j * np.angle(v)))
    return np.angle(z) * 0.25, abs(z) / max(1.0e-8, np.sum(abs(v) ** 1.5))


def warp(p, m):
    return affine_transform(p, [*m[0, :2], *m[1, :2], *m[:, 2]])


def scene(p, rgb, g):
    if (
        p.geom_type != "Polygon"
        or p.is_empty
        or not p.is_valid
        or not np.isfinite(g)
        or g <= 0
        or rgb.ndim != 3
        or rgb.shape[-1] != 3
    ):
        raise ValueError("Invalid roof")
    theta, weight = axis(p)
    # Ask long, visible straight segments inside the target whether they agree on an axis.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines = lsd.detect(gray)[0]
    angle = theta
    reliability = 0.0
    if lines is not None:
        a, b = lines.reshape(-1, 2, 2).transpose(1, 0, 2)
        d = (b - a) * g
        v = d[:, 0] + 1j * d[:, 1]
        centers = np.rint((a + b) / 2).astype(int)
        cover = mask(p.buffer(0.85 / g), rgb.shape)
        use = cover[centers[:, 1], centers[:, 0]].astype(bool) & (abs(v) > 1.1)
        z = v[use]
        bearing = np.angle(np.exp(4j * (np.angle(z) - theta))) / 4
        votes = abs(z) ** 1.45 * np.exp(-0.5 * (bearing / 0.23) ** 2)
        if votes.sum() > 8:
            shift = np.angle(np.sum(votes * np.exp(4j * bearing))) / 4
            common = abs(np.sum(votes * np.exp(4j * bearing))) / votes.sum()
            reliability = common * votes.sum() / (abs(z) ** 1.45).sum()
            if reliability > 0.45 and abs(shift) < 0.19:
                angle = theta + shift * min(0.95, reliability * 1.18)
    return matrix(p, angle), np.array([theta, angle, weight, reliability])


def matrix(p, theta):
    rotation = cv2.getRotationMatrix2D((0.0, 0.0), np.degrees(theta), 1.0)[:, :2]
    x = np.asarray(p.exterior.coords) @ rotation.T
    mid = (x.max(0) + x.min(0)) * 0.5
    scale = (SIZE - 1) / (1.40 * max(np.ptp(x, axis=0).max(), 24))
    return np.column_stack([rotation * scale, (SIZE - 1) * 0.5 - mid * scale])


def photo(rgb, m):
    return backbone.warp(rgb, m, SIZE)


def cue(rgb, rough):
    a = backbone.features(rgb, rough)
    # Soft cue limits the effect of copying a clipped or deformed corner.
    a[3] = cv2.GaussianBlur(a[3], (15, 15), 3.0)
    return a


def contour_net():
    m = backbone.Extent()
    # Full coverage, upper surface and supervised edges for both surfaces.
    m.end[-1] = nn.Conv2d(16, 4, 1)
    return m


def objective(logits, y):
    z = logits[:, :2]
    prob = z.sigmoid()
    edges = F.max_pool2d(y, 3, 1, 1) + F.max_pool2d(-y, 3, 1, 1)
    band = F.max_pool2d(edges, 5, 1, 2)
    w = 1 + 2 * band + 2.5 * (y[:, 0:1] - y[:, 1:2]).clamp_min(0)
    ce = (w * F.binary_cross_entropy_with_logits(z, y, reduction="none")).mean()
    edge = F.binary_cross_entropy_with_logits(logits[:, 2:], edges, reduction="none")
    # Long, consistent eaves also constrain a corner where one side disappears.
    reserve = F.relu(prob[:, 1] - prob[:, 0]).mean()
    dice = 1 - ((2 * (prob * y).sum((2, 3)) + 1) / ((prob + y).sum((2, 3)) + 1)).mean()
    return ce + dice + 0.27 * (edge * (1 + 6 * edges)).mean() + 0.3 * reserve


@torch.inference_mode()
def fields(model, batch):
    x = torch.from_numpy(np.stack([cue(a, r) for a, r in batch])).to(
        next(model.parameters()).device
    )
    outputs = []
    for k in range(4):
        z = model(torch.rot90(x, k, (-2, -1))).sigmoid()
        outputs.append(torch.rot90(z, -k, (-2, -1)))
    votes = torch.stack(outputs)
    return (
        torch.cat((votes.mean(0), votes[:, :, :2].std(0)), dim=1)
        .movedim(1, -1)
        .contiguous()
        .cpu()
        .numpy()
    )
