"""Masked spatial prediction alongside a supervised per-component loss on native Vicmap.

Adapt the paired views and EMA target in Tekne to aligned aerial patches. The
teacher sees the clean view. Blank contiguous blocks in the student *before*
encoding. Each prediction must identify the target patch among other masked
locations, not regrow imagery. The comparison head sees identical damage.
"""

import copy
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from shapely import Polygon
from torch import nn

from ..roof_corner_anchors import evidence
from . import train_eave_pivots as first
from .reserve_eave_context import DEV, OUT, ROOT, SPLIT, data, files, read, sam, seal, verify

SIZE = 64
HEADS = ["direct", "context"]
RECORD = OUT / "embedding.json"


def scene(r):
    return data.scene(r["photo"], r["sha"], sam(r).parent.parent == data.BASE)


def render(p, sh):
    a = np.zeros(sh, "uint8")
    cv2.fillPoly(
        a, [np.round(np.array(r.coords)).astype("i") for r in [p.exterior, *p.interiors]], 1
    )
    return a > 0


def window(sc, p):
    x, y, X, Y = p.bounds
    width = max(100, round(max(X - x, Y - y) * 1.32 + 36))
    left = round((x + X - width) / 2)
    top = round((y + Y - width) / 2)
    height, w = sc.im.shape[:2]
    box = (slice(max(0, top), min(height, top + width)), slice(max(0, left), min(w, left + width)))
    chip = (
        slice(max(0, -top), min(width, height - top)),
        slice(max(0, -left), min(width, w - left)),
    )

    def crop(field):
        a = np.zeros((width, width, *field.shape[2:]), "f")
        a[chip] = field[box]
        return cv2.resize(a, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

    def expand(field):
        a = np.zeros((height, w, field.shape[-1]), "f")
        a[box] = cv2.resize(field, (width, width))[chip]
        return a

    z = evidence(sc.im, p, sc.cache)
    raw = np.dstack((crop(z.signals[:, :, :3]), crop(z.signals[:, :, 3:])))
    raw[:, :, :3] = (raw[:, :, :3] - 0.45) * 3
    return torch.from_numpy(raw.transpose(2, 0, 1).copy()), crop, expand


def train_item(sc, r):
    p = Polygon(*r["primary"])
    q = Polygon(*r["full"])
    data_, crop, _ = window(sc, q)
    a = crop(render(p, sc.im.shape[:2])) >= 0.5
    b = crop(render(q, sc.im.shape[:2])) >= 0.5
    return data_, torch.from_numpy(np.where(a, 1, b * 2).astype("int64"))


def layer(i, o, k=3, d=1):
    return nn.Sequential(
        nn.Conv2d(i, o, k, padding=d * (k // 2), dilation=d), nn.GroupNorm(4, o), nn.SiLU()
    )


class Components(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            layer(8, 16),
            nn.AvgPool2d(2),
            layer(16, 24),
            layer(24, 24, d=2),
            layer(24, 24, d=4),
            layer(24, 24, d=2),
        )
        self.predictor = nn.Sequential(layer(24, 32), nn.Conv2d(32, 24, 1))
        self.decode = nn.Sequential(layer(32, 16), nn.Conv2d(16, 3, 1))

    def forward(self, x):
        z = self.encoder(x)
        return self.decode(torch.cat([x, F.interpolate(z, scale_factor=2, mode="bilinear")], 1)), z


def train(x, y, masked, seed):
    torch.manual_seed(seed)
    net = Components()
    teacher = copy.deepcopy(net.encoder).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.006)
    weights = torch.tensor([0.65, 1.0, 2.3])
    history = []
    for step in range(210):
        idx = torch.randint(0, len(y), (6,))
        dims = (2, 3)
        clean = torch.rot90(x[idx], step % 4, dims)
        label = torch.rot90(y[idx], step % 4, (1, 2))
        if (step // 4) % 2:
            clean = clean.flip(3)
            label = label.flip(2)
        holes = torch.rand((len(idx), 1, 8, 8)) < 0.18
        mask = F.interpolate(holes.float(), scale_factor=8)
        inp = clean.clone()
        inp[:, :3] += torch.randn(6, 3, 1, 1) * 0.085
        out, z = net(torch.cat([inp * (1 - mask), mask], 1))
        loss = F.cross_entropy(out, label, weight=weights)
        err = torch.tensor(0.0)
        if masked:

            def patches(a, holes=holes):
                return F.normalize(F.avg_pool2d(a, 4).permute(0, 2, 3, 1)[holes[:, 0]], dim=1)

            with torch.no_grad():
                target = patches(teacher(torch.cat([clean, mask * 0], 1)))
            pred = patches(net.predictor(z))
            err = F.cross_entropy(pred @ target.T / 0.12, torch.arange(len(pred)))
        opt.zero_grad()
        (loss + 0.095 * err).backward()
        opt.step()
        with torch.no_grad():
            for a, b in zip(teacher.parameters(), net.encoder.parameters(), strict=True):
                a.lerp_(b, 0.035)
        if step in [0, 69, 139, 209]:
            history.append([step, round(loss.item(), 5), round(err.item(), 5)])
    return net.eval(), history


@torch.no_grad()
def probs(net, x):
    a = torch.cat([x, x[:, :1] * 0], 1)
    return torch.stack(
        [net(a.rot90(i, (2, 3)))[0].rot90(-i, (2, 3)).softmax(1) for i in range(4)]
    ).mean(0)


def maps(nets, sc, p):
    x, _, expand = window(sc, p)
    return {k: expand(probs(net, x[None])[0].permute(1, 2, 0).numpy()) for k, net in nets.items()}


def weights(k, i):
    return ROOT / f"{k}-{i}.pt"


def load(i):
    result = {}
    for k in HEADS:
        net = Components()
        net.load_state_dict(torch.load(weights(k, i), weights_only=True, map_location="cpu"))
        result[k] = net.eval()
    return result


def metrics(p, y):
    pred = p.argmax(1)
    result = {}
    for ident, role in [(1, "primary"), (2, "additional"), (0, "background")]:
        a = pred == ident
        b = y == ident
        result[role] = round((a & b).sum().item() / max(1, (a | b).sum().item()), 5)
    result["footprint"] = round(
        ((pred != 0) & (y != 0)).sum().item() / max(1, ((pred != 0) | (y != 0)).sum().item()), 5
    )
    return result


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    verify()
    dev = read(DEV)
    folds = read(first.META)["folds"]
    records = dev["train"] + dev["calibration"]
    split = np.array([folds[r["sha"]] if r["role"] == "train" else 3 for r in records])
    x, y = [torch.stack(v) for v in zip(*(train_item(scene(r), r) for r in records), strict=True)]
    log = {}
    paths = []
    for i in [3, 0, 1, 2]:
        trainset = (split != i) & (split != 3)
        for k in HEADS:
            net, steps = train(x[trainset], y[trainset], k == "context", 771 + i)
            report = metrics(probs(net, x[split == i]), y[split == i])
            print(k, i, steps[-1], report)
            log[k + str(i)] = dict(
                loss=steps, n=int(trainset.sum()), check=int((split == i).sum()), quality=report
            )
            path = weights(k, i)
            if path.exists():
                state = torch.load(path, weights_only=True)
                if not all(torch.equal(state[a], b) for a, b in net.state_dict().items()):
                    raise ValueError(path)
            else:
                torch.save(net.state_dict(), path)
            paths.append(path)
    seal(
        RECORD,
        dict(folds=folds, history=log, files=files(Path(__file__), SPLIT, first.META, *paths)),
    )


if __name__ == "__main__":
    main()
