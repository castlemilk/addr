"""Learn an offset distribution for each eave. Preserve incidence at polygon vertices."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from shapely.geometry import Polygon, box, shape
from torch import nn

from .. import roof_corner_anchors as edges
from . import train_roof_decoder as fit
from .infer_roof_decoder import save

DIR = fit.WORK / "side"
OUT = fit.OUT / "side"
GRID = np.arange(-45, 46) * 0.1
RADIUS = 22
SEED = 23019
ARMS = ("rgb", "features")


def ribbons(rgb, latent, p, g, offsets=None):
    """Sample in metres directly on original pixels. No truth or hint pixels in the channels."""
    if g <= 0 or not np.isfinite(g) or latent.shape != (32, 72, 72):
        raise ValueError("Unregistered inputs")
    a, t, n, length = edges.spans(p)
    h, w = rgb.shape[:2]
    # Tangential jitter makes near-corner probes robust to neighbouring edge displacement.
    ends = length[:, None] * np.linspace(0.055, 0.945, 24)[None, :]
    if offsets is not None:
        ends = ends + (offsets[:, 0:1] + offsets[:, 1:2] * np.linspace(-0.5, 0.5, 24)) / g
    at = a[:, None] + t[:, None] * ends[..., None]
    xy = at[:, None] + (GRID / g)[None, :, None, None] * n[:, None, None]
    rgb = edges.sample(rgb.astype("f") / 127.5 - 1, xy)
    grad = np.gradient(rgb, axis=1)
    inputs = np.concatenate(
        [rgb, 3 * grad, 3 * np.abs(grad), np.sqrt((grad * grad).sum(-1, keepdims=True)) * 4], -1
    )
    # Along-side statistics are independent of point ordering and resolution.
    appearance = np.concatenate([inputs.mean(2), inputs.std(2), np.median(inputs, axis=2)], -1)
    latentxy = (xy + 0.5) * [72 / w, 72 / h] - 0.5
    field = edges.sample(np.moveaxis(latent, 0, -1).copy(), latentxy).mean(2)
    return np.concatenate([appearance, field], -1).transpose(0, 2, 1).astype("f")


class EaveNet(nn.Module):
    """Translation equivariance along the normal, with valid context at both search limits."""

    def __init__(self, with_sam):
        super().__init__()
        self.num = 62 if with_sam else 30
        self.head = nn.Sequential(
            nn.Conv1d(self.num, 40, 1),
            nn.GroupNorm(5, 40),
            nn.SiLU(),
            nn.Conv1d(40, 40, 5),
            nn.SiLU(),
            nn.Conv1d(40, 32, 5, dilation=2),
            nn.SiLU(),
            nn.Conv1d(32, 24, 5, dilation=2),
            nn.SiLU(),
            nn.Conv1d(24, 1, 1),
        )

    def forward(self, x):
        return self.head(x[:, : self.num])[:, 0]


def intersect(p, g, delta, size):
    """Adjacent lines share a single intersection. No splitting, merging or crossing setbacks."""
    a, t, n, span = edges.spans(p)
    delta = np.asarray(delta, dtype=float)
    if delta.shape != (len(n),) or not np.isfinite(delta).all() or g <= 0:
        raise ValueError("Invalid displacement")
    if p.interiors or not np.any(delta) or not p.is_valid:
        return p
    mat = np.stack([n, np.roll(n, 1, axis=0)], 1)
    if (np.abs(np.linalg.det(mat)) < 0.65).any():
        return p
    rhs = np.stack([delta, np.roll(delta, 1)], 1) / g
    move = np.linalg.solve(mat, rhs[..., None])[..., 0]
    xy = a + move
    runs = np.sum((np.roll(xy, -1, axis=0) - xy) * t, axis=1)
    if (runs < np.maximum(0.35 / g, 0.38 * span)).any() or (runs > span + 3.2 / g).any():
        return p
    q = Polygon(xy)
    w, h = size
    if (
        not q.is_valid
        or q.is_empty
        or not box(0, 0, w - 1, h - 1).covers(q)
        or not 0.5 <= q.area / p.area <= 1.45
        or p.intersection(q).area / p.union(q).area < 0.48
    ):
        return p
    return q


def build(role, stats):
    rng = np.random.default_rng(SEED + int(role != "train"))
    bank = []
    for _, r, s in fit.training(role):
        with Image.open(s["photo"]) as img:
            im = np.array(img.convert("RGB"))
        _, latent = fit.inputs(im, r["sha"], stats)
        p = shape(r["full"])
        g = s["g"]
        span = edges.spans(p)[3]
        for j in range(5 if role == "train" else 1):
            perturb = rng.normal(0, [0.42, 0.26], size=(len(span), 2)) if j else None
            bank.append(ribbons(im, latent, p, g, perturb)[span * g >= 1.0])
    return torch.tensor(np.concatenate(bank))


def step(net, full, ids, rng, noise):
    m = len(ids)
    dn = torch.randint(-12, 13, (m,), generator=rng)
    take = dn[:, None] + torch.arange(12, 79)
    x = full[ids].gather(2, take[:, None].expand(-1, full.shape[1], -1))
    if noise:
        x = x * torch.empty(m, 1, 1).uniform_(0.82, 1.18, generator=rng)
        x = x + torch.randn(x.shape, generator=rng) * 0.025
    z = net(x)
    target = -dn + z.shape[-1] // 2
    d = torch.arange(z.shape[1])[None] - target[:, None]
    weights = torch.softmax(-0.5 * (d / 1.4) ** 2, 1)
    loss = -(weights * z.log_softmax(1)).sum(1).mean()
    return loss, (target - z.argmax(1)).abs().float().mean()


def train(arm, data, val):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = EaveNet(arm == "features")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 32, eta_min=0.0002)
    logs = []
    best = 1e8
    for epoch in range(32):
        model.train()
        for idx in torch.randperm(len(data), generator=rng).split(80):
            optimizer.zero_grad(set_to_none=True)
            loss, _ = step(model, data, idx, rng, True)
            loss.backward()
            optimizer.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            val_loss, e = step(
                model, val, torch.arange(len(val)), torch.Generator().manual_seed(SEED), False
            )
        logs.append([val_loss.item(), e.item() / 10])
        if val_loss.item() < best:
            best = val_loss.item()
            chosen = epoch
            state = {k: t.detach().clone() for k, t in model.state_dict().items()}
    with (DIR / f"{arm}.pt").open("xb") as f:
        torch.save(state, f)
    print(arm, chosen, logs[chosen])
    return dict(chosen=chosen, curve=logs)


def load(arm):
    net = EaveNet(arm == "features")
    net.load_state_dict(torch.load(DIR / f"{arm}.pt", map_location="cpu", weights_only=True))
    return net.eval()


def main():
    fit.verify()
    fit.splits()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    DIR.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    stats = fit.load_stats()
    data, val = [build(k, stats) for k in ("train", "calibration")]
    print(data.shape, val.shape)
    results = {k: train(k, data, val) for k in ARMS}
    paths = [DIR / f"{k}.pt" for k in ARMS] + [
        fit.FIT,
        fit.STATS,
        Path(__file__),
        Path(edges.__file__),
    ]
    save(
        OUT / "fit.json",
        dict(
            trainSides=len(data) // 5,
            valSides=len(val),
            seed=SEED,
            arms=results,
            files={str(k): fit.digest(k) for k in paths},
        ),
    )


if __name__ == "__main__":
    main()
