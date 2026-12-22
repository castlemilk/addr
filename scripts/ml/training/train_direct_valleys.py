"""Train the direct valley detector from seeded random weights on geographically split roofs."""

import argparse
import hashlib
import json
import math
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..direct_valleys import SIDE, inputs
from .prepare_direct_valleys import WORK, input_hash
from .valley_endpoint_cases import batches

SEED = 8172
GRID = SIDE // 2
# Detection channels: centre, centreline, tips, cos(2θ), sin(2θ), log half-length,
# and the x/y displacement to the centre. Opposite line directions are equivalent.
CHANNELS = 8


class Conv(nn.Sequential):
    def __init__(self, cin, cout, stride=1):
        super().__init__(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU()
        )


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.path = nn.Sequential(
            Conv(width, width),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, x):
        return F.relu(x + self.path(x))


class ValleyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.detail = nn.Sequential(Conv(4, 20, 2), Block(20))
        self.roof = nn.Sequential(Conv(20, 32, 2), Block(32))
        self.context = nn.Sequential(Conv(32, 48, 2), Block(48), Conv(48, 64, 2), Block(64))
        self.up_roof = nn.Sequential(Conv(96, 36), Block(36))
        self.up_detail = nn.Sequential(Conv(56, 28), Block(28))
        self.head = nn.Conv2d(28, CHANNELS, 1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[:3].fill_(-2.5)

    def forward(self, x):
        d = self.detail(x)
        r = self.roof(d)
        c = self.context(r)
        r = self.up_roof(torch.cat([r, F.interpolate(c, size=r.shape[2:], mode="nearest")], 1))
        d = self.up_detail(torch.cat([d, F.interpolate(r, size=d.shape[2:], mode="nearest")], 1))
        return self.head(d)


def target(row, bern, mask):
    # Head cell (x,y) is centred at chip pixel (2x+0.5, 2y+0.5).
    yy, xx = np.mgrid[:GRID, :GRID].astype(np.float32)
    t = np.zeros((10, GRID, GRID), np.float32)
    t[9] = (
        cv2.dilate((mask[1::2, 1::2] > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
        if bern
        else 0
    )
    if not bern:
        for pts in row["negatives"]:
            a, b = np.rint((np.asarray(pts) - 0.5) / 2).astype(int)
            cv2.line(t[9], tuple(a), tuple(b), 1, 3)
    nearest = np.full_like(xx, np.inf)
    for line in row["lines"]:
        a, b = (np.asarray(line, np.float32) - 0.5) / 2
        vec = b - a
        length = np.linalg.norm(vec)
        if length < 0.5:
            continue
        ux, uy = vec / length
        mx, my = (a + b) / 2
        along = np.clip((xx - a[0]) * ux + (yy - a[1]) * uy, 0, length)
        d2 = (xx - a[0] - along * ux) ** 2 + (yy - a[1] - along * uy) ** 2
        mid2 = (xx - mx) ** 2 + (yy - my) ** 2
        end2 = np.minimum((xx - a[0]) ** 2 + (yy - a[1]) ** 2, (xx - b[0]) ** 2 + (yy - b[1]) ** 2)
        for i, distance, sigma in ((0, mid2, 0.95), (1, d2, 0.75), (2, end2, 0.90)):
            t[i] = np.maximum(t[i], np.exp(-distance / (2 * sigma**2)))
        at = (d2 < 2.25) & (d2 < nearest)
        nearest[at] = d2[at]
        t[3, at], t[4, at] = ux * ux - uy * uy, 2 * ux * uy
        t[5, at] = np.log(max(length / 8, 0.1))
        t[6, at], t[7, at] = (mx - xx[at]) / 4, (my - yy[at]) / 4
        t[8, at] = np.exp(-d2[at] / 2)
        t[9, d2 <= 9] = 1
    return t


class Corpus:
    def __init__(self, split):
        chips, targets, self.rows, self.areas = [], [], [], {}
        self.input_hashes = {}
        keys = set()
        for key, group in sorted(batches(split)):
            with np.load(WORK / split / f"{key}-{group}.npz", allow_pickle=False) as data:
                raw_rows = str(data["rows"])
                rows = json.loads(raw_rows)
                batch = data["chips"]
                self.input_hashes[f"{group}/{key}"] = input_hash(batch, raw_rows)
                self.areas[f"{group}/{key}"] = str(data["identity"])
                for chip, row in zip(batch, rows, strict=True):
                    physical = ("bern" if group == "bern" else "nz", row["roof"])
                    if physical in keys:
                        raise ValueError(f"Repeated roof in {split}: {physical}")
                    keys.add(physical)
                    chips.append(chip)
                    targets.append(target(row, group == "bern", chip[..., 3]).astype(np.float16))
                    self.rows.append({**row, "country": physical[0]})
        self.ids = keys
        self.chips = np.stack(chips)
        self.targets = np.stack(targets)
        self.positive = np.array([bool(r["lines"]) for r in self.rows])
        self.marks = sum(len(r["lines"]) for r in self.rows)

    def batch(self, idx, device):
        return (
            torch.from_numpy(inputs(self.chips[idx])).to(device),
            torch.from_numpy(self.targets[idx].astype(np.float32)).to(device),
        )


def augment(x, y, rng):
    flip_x, flip_y, transpose = rng.integers(0, 2, 3)
    if transpose:
        x, y = x.transpose(2, 3), y.transpose(2, 3).contiguous()
        y[:, 3] *= -1
        y[:, [6, 7]] = y[:, [7, 6]]
    for on, axis, offset in ((flip_x, 3, 6), (flip_y, 2, 7)):
        if on:
            x, y = x.flip([axis]), y.flip([axis])
            y[:, 4] *= -1
            y[:, offset] *= -1
    angle = rng.uniform(-math.pi / 4, math.pi / 4)
    zoom = rng.uniform(0.88, 1.12)
    c, s = math.cos(angle), math.sin(angle)
    affine = x.new_tensor(
        [
            [c / zoom, -s / zoom, rng.uniform(-0.06, 0.06)],
            [s / zoom, c / zoom, rng.uniform(-0.06, 0.06)],
        ]
    ).expand(x.shape[0], -1, -1)

    def warp(z):
        grid = F.affine_grid(affine, z.shape, align_corners=False)
        return F.grid_sample(z, grid, align_corners=False)

    x = warp(x)
    y = warp(torch.cat([y[:, :3], y[:, 3:8] * y[:, 8:9], y[:, 8:]], 1))
    y[:, 3:8] /= y[:, 8:9].clamp_min(0.001)
    co, si, dx, dy = (y[:, i].clone() for i in (3, 4, 6, 7))
    y[:, 3] = math.cos(2 * angle) * co + math.sin(2 * angle) * si
    y[:, 4] = -math.sin(2 * angle) * co + math.cos(2 * angle) * si
    y[:, 5] += math.log(zoom)
    y[:, 6], y[:, 7] = zoom * (c * dx + s * dy), zoom * (-s * dx + c * dy)
    rgb = x[:, :3] * float(rng.uniform(0.76, 1.24)) + float(rng.uniform(-0.32, 0.32))
    return torch.cat([rgb, x[:, 3:]], 1), y


def loss_fn(out, target_maps):
    heat = target_maps[:, :3]
    valid = target_maps[:, 9:10]
    # Normalize positive and known-background terms separately to retain sparse valley signal.
    pos = heat.square() * valid
    neg = (1 - heat).pow(4) * valid
    p = out[:, :3].sigmoid()
    axes = (0, 2, 3)
    lp = (pos * (1 - p) * F.softplus(-out[:, :3])).sum(axes) / pos.sum(axes).clamp_min(1)
    ln = (neg * p.square() * F.softplus(out[:, :3])).sum(axes) / neg.sum(axes).clamp_min(1)
    w = target_maps[:, 8]
    reg = F.smooth_l1_loss(out[:, 3:], target_maps[:, 3:8], reduction="none", beta=0.32)
    reg = (reg * w[:, None]).sum(axes) / w.sum().clamp_min(1)
    return (lp + 5 * ln).mean() + 0.7 * (reg[0] + reg[1]) + 0.7 * reg[2] + 0.35 * (reg[3] + reg[4])


def state_hash(model):
    h = hashlib.sha256()
    for name, val in model.state_dict().items():
        h.update(name.encode())
        h.update(val.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train, val = Corpus("train"), Corpus("validation")
    if train.ids & val.ids:
        raise ValueError("A physical roof crossed the training/validation boundary")
    model = ValleyNet()
    init_hash = state_hash(model)
    print(
        "from scratch",
        device,
        "roofs",
        len(train.rows),
        len(val.rows),
        "marks",
        train.marks,
        val.marks,
        flush=True,
    )
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.006)
    positive = np.flatnonzero(train.positive)
    negative = np.flatnonzero(~train.positive)
    # Fixed stratified development subset for epoch selection. Threshold tuning uses all validation roofs.
    val_ids = np.r_[
        rng.choice(np.flatnonzero(val.positive), min(180, sum(val.positive)), False),
        rng.choice(np.flatnonzero(~val.positive), min(180, sum(~val.positive)), False),
    ]
    rng.shuffle(val_ids)
    best = math.inf
    history = []
    out = WORK / "model.pt"
    for epoch in range(args.epochs):
        t0 = time.monotonic()
        lr = args.lr * (0.12 + 0.88 * (1 + math.cos(math.pi * epoch / args.epochs)) / 2)
        optimizer.param_groups[0]["lr"] = lr
        model.train()
        running = torch.zeros((), device=device)
        for _ in range(args.steps):
            n = int(args.batch * 0.65)
            idx = np.r_[rng.choice(positive, n), rng.choice(negative, args.batch - n)]
            x, y = augment(*train.batch(idx, device), rng)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            running += loss.detach()
        model.eval()
        losses = []
        with torch.inference_mode():
            for idx in np.array_split(val_ids, math.ceil(len(val_ids) / args.batch)):
                x, y = val.batch(idx, device)
                losses.append(loss_fn(model(x), y).item() * len(idx))
        value = sum(losses) / len(val_ids)
        record = dict(
            epoch=epoch + 1,
            lr=lr,
            train=running.item() / args.steps,
            validation=value,
            seconds=round(time.monotonic() - t0, 2),
        )
        history.append(record)
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite validation loss")
        if value < best:
            best = value
            torch.save(
                dict(state={k: v.cpu() for k, v in model.state_dict().items()}, epoch=epoch + 1),
                out.with_suffix(".tmp"),
            )
            os.replace(out.with_suffix(".tmp"), out)
        print(json.dumps(record), flush=True)
        (WORK / "training.json").write_text(
            json.dumps(
                dict(
                    seed=SEED,
                    device=str(device),
                    initSha256=init_hash,
                    inputHashes={"train": train.input_hashes, "validation": val.input_hashes},
                    parameters=sum(p.numel() for p in model.parameters()),
                    config=vars(args),
                    epochs=history,
                    train=dict(roofs=len(train.rows), valleys=train.marks, areas=train.areas),
                    validation=dict(roofs=len(val.rows), valleys=val.marks, areas=val.areas),
                ),
                indent=2,
            )
        )


def export():
    model = ValleyNet()
    saved = torch.load(WORK / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state"])
    model.eval()
    sample = torch.zeros(1, 4, SIDE, SIDE)
    # A single portable file, with all learned tensors embedded.
    pending = WORK / f"candidate-{os.getpid()}.onnx"
    torch.onnx.export(
        model,
        sample,
        str(pending),
        dynamo=False,
        opset_version=17,
        input_names=["roof"],
        output_names=["valleys"],
        dynamic_axes={"roof": {0: "batch"}, "valleys": {0: "batch"}},
    )
    os.replace(pending, WORK / "candidate.onnx")
    return saved["epoch"], state_hash(model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--steps", type=int, default=105)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0018)
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    if not args.export_only:
        run(args)
    print("exported", export(), flush=True)
