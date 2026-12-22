"""Fit an aerial-to-crease model. Surveyed interiors are available only to training and grading."""

import argparse
import hashlib
import math
import os
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..roof_line_field import SIZE
from .roof_line_field_data import OUT, WORK
from .small_eave_returns import digest, read, write


def block(incoming, outgoing, stride=1):
    return nn.Sequential(
        nn.Conv2d(incoming, outgoing, 3, stride, 1, bias=False),
        nn.BatchNorm2d(outgoing),
        nn.ReLU(inplace=True),
        nn.Conv2d(outgoing, outgoing, 3, 1, 1, bias=False),
        nn.BatchNorm2d(outgoing),
        nn.ReLU(inplace=True),
    )


class LineField(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = block(4, 16)
        self.down = nn.ModuleList(
            block(a, b, 2) for a, b in [(16, 24), (24, 40), (40, 64), (64, 96)]
        )
        self.up = nn.ModuleList(
            block(a + b, b) for a, b in [(96, 64), (64, 40), (40, 24), (24, 16)]
        )
        self.head = nn.Conv2d(16, 8, 1)

    def forward(self, x):
        x = torch.cat(((x[:, :3] - 0.42) * 3.8, x[:, 3:] - 0.5), 1)
        features = [self.first(x)]
        for down in self.down:
            features.append(down(features[-1]))
        x = features[-1]
        for i, up in enumerate(self.up):
            x = up(
                torch.cat((F.interpolate(x, scale_factor=2, mode="nearest"), features[-2 - i]), 1)
            )
        return self.head(x)


def augment(x, y, rng):
    k = int(rng.integers(4))
    if k:
        x = torch.rot90(x, k, (-2, -1))
        y = torch.rot90(y, k, (-2, -1))
        if k % 2:
            y[:, 4:6] = 1 - y[:, 4:6]
        gx, gy = y[:, 6].clone(), y[:, 7].clone()
        y[:, 6], y[:, 7] = [(gy, 1 - gx), (1 - gx, 1 - gy), (1 - gy, gx)][k - 1]
    if rng.random() < 0.5:
        x = x.flip((-1,))
        y = y.flip((-1,))
        y[:, 5] = 1 - y[:, 5]
        y[:, 6] = 1 - y[:, 6]
    rgb = x[:, :3]

    def rand(shape):
        return torch.rand(shape, device=x.device)

    x = x.clone()
    if rng.random() < 0.55:
        scale = float(rng.uniform(0.42, 0.88))
        rgb = F.interpolate(
            F.interpolate(rgb, scale_factor=scale, mode="bilinear", align_corners=False),
            size=(SIZE, SIZE),
            mode="bilinear",
            align_corners=False,
        )
    n = len(x)
    rgb = rgb * (0.7 + 0.65 * rand((n, 3, 1, 1))) + (0.12 * rand((n, 1, 1, 1)) - 0.06)
    if rng.random() < 0.65:
        grid = torch.linspace(-1, 1, SIZE, device=x.device)
        side = (
            grid[None, None, :] * (2 * rand((n, 1, 1)) - 1)
            + grid[None, :, None] * (2 * rand((n, 1, 1)) - 1)
            + 0.95 * (rand((n, 1, 1)) - 0.5)
        )
        shadow = torch.sigmoid(side[:, None] * (18 + 35 * rand((n, 1, 1, 1))))
        rgb = rgb * (1 - shadow * (0.17 + 0.52 * rand((n, 1, 1, 1))))
    x[:, :3] = rgb.clamp(0, 1)
    return x, y


def cost(p, y):
    t = y[:, :4]
    w = 0.65 + 6 * t
    bce = F.binary_cross_entropy_with_logits(p[:, :4], t, weight=w, reduction="none").mean(
        (0, 2, 3)
    )
    prob = p[:, :4].sigmoid()
    dice = 1 - (2 * (prob * t).sum((0, 2, 3)) + 2) / (
        (prob.square() + t.square()).sum((0, 2, 3)) + 2
    )
    line = (bce + 0.40 * dice) * p.new_tensor([1.0, 1.0, 1.4, 0.9])
    along = t[:, :3].amax(dim=1, keepdim=True)

    def reg(pred, truth, mask):
        err = F.smooth_l1_loss(pred.tanh(), 2 * truth - 1, reduction="none")
        return (err * mask).sum() / (2 * mask.sum() + 1)

    return (
        line.mean()
        + 0.33 * reg(p[:, 4:6], y[:, 4:6], along)
        + 0.9 * reg(p[:, 6:8], y[:, 6:8], y[:, 8:9])
    )


def train(steps, batch):
    torch.manual_seed(67317)
    torch.set_num_threads(4)
    rng = np.random.default_rng(67317)
    source = read(OUT / "training-sources.json")
    xs, ys, rows = [], [], []
    for tile, s in sorted(source.items()):
        data = WORK / (tile + ".npz")
        assert digest(data) == s["array"]
        with np.load(data) as archive:
            xs.append(archive["x"])
            ys.append(archive["y"])
        rows.extend(read(WORK / (tile + ".json")))
    assert len({r["id"] for r in rows}) == len(rows)
    x = torch.from_numpy(np.concatenate(xs)).permute(0, 3, 1, 2)
    y = torch.from_numpy(np.concatenate(ys))
    val = np.array(
        [int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16) % 9 == 0 for r in rows]
    )
    positive = np.array([bool(r["marks"]["valley"]) for r in rows])
    labels = [np.flatnonzero(~val & v) for v in (positive, ~positive)]
    valid = np.flatnonzero(val)
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    def get(ids):
        return x[ids].to(device=device, dtype=torch.float32) / 255, y[ids].to(
            device=device, dtype=torch.float32
        ) / 255

    net = LineField().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.0004)
    best = float("inf")
    log = []
    print(
        dict(
            source=len(rows),
            fit=int((~val).sum()),
            validation=len(valid),
            valleyPositive=int(positive.sum()),
            device=device,
            batch=batch,
        ),
        flush=True,
    )
    for i in range(steps):
        scale = min(1.0, (i + 1) / 35) * (0.13 + 0.87 * (1 + math.cos(math.pi * i / steps)) / 2)
        for group in opt.param_groups:
            group["lr"] = 0.0015 * scale
        ids = np.concatenate(
            [
                rng.choice(pool, n)
                for pool, n in zip(labels, [batch // 2, batch - batch // 2], strict=True)
            ]
        )
        xx, yy = augment(*get(ids), rng)
        opt.zero_grad(set_to_none=True)
        loss = cost(net(xx), yy)
        loss.backward()
        opt.step()
        if (i + 1) % 100 == 0 or i == steps - 1:
            net.eval()
            with torch.inference_mode():
                values = [
                    float(cost(net(a), b))
                    for a, b in (
                        get(chunk)
                        for chunk in np.array_split(valid, max(1, math.ceil(len(valid) / batch)))
                    )
                ]
            metric = float(np.mean(values))
            log.append(dict(step=i + 1, loss=metric))
            print(i + 1, round(metric, 5), flush=True)
            if metric < best:
                best = metric
                torch.save(net.cpu().state_dict(), WORK / "best.pt")
                net.to(device)
            net.train()
    net = LineField().cpu()
    net.load_state_dict(torch.load(WORK / "best.pt", map_location="cpu", weights_only=True))
    net.eval()
    test = x[valid[:1]].float() / 255
    path = WORK / "field.onnx"
    torch.onnx.export(
        net,
        test,
        path,
        input_names=["roof"],
        output_names=["fields"],
        opset_version=17,
        dynamo=False,
    )
    from ..roof_line_field import _session

    ort = _session(path, digest(path))
    np.testing.assert_allclose(
        net(test).detach().numpy(), ort.run(None, {"roof": test.numpy()})[0], rtol=3e-4, atol=3e-4
    )
    write(
        OUT / "training.json",
        dict(
            weights=digest(path),
            sources=digest(OUT / "training-sources.json"),
            fit=int((~val).sum()),
            validation=len(valid),
            fitValleyPositive=int((positive & ~val).sum()),
            steps=steps,
            batch=batch,
            validationLoss=log,
        ),
    )
    print("Exported", path, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--steps", type=int, default=5000)
    cli.add_argument("--batch", type=int, default=24)
    args = cli.parse_args()
    train(args.steps, args.batch)
    if sys.platform == "darwin":
        os._exit(0)
