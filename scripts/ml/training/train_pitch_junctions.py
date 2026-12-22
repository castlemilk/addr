"""Train a two-role, full-span voter on separate development roofs."""

import argparse
import hashlib
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .. import roof_line_field as field
from . import roof_line_field_data as parent
from .pitch_junction_data import OUT, WORK
from .small_eave_returns import digest, read, write
from .train_roof_line_field import LineField


def orient(x, target, turns, mirror):
    x = torch.rot90(x, turns, (-2, -1))
    y = torch.rot90(target, turns, (-2, -1)).clone()
    for _ in range(turns):
        dx = y[:, :, 2].clone()
        y[:, :, 2] = y[:, :, 3]
        y[:, :, 3] = -dx
    if turns % 2:
        y[:, :, 4:6] *= -1
    if mirror:
        x, y = x.flip((-1,)), y.flip((-1,))
        y[:, :, 2] *= -1
        y[:, :, 5] *= -1
    return x, y


def cost(output, y):
    pred = output.reshape_as(y)
    truth = y[:, :, :2]
    p = pred[:, :, :2].sigmoid()
    axes = (0, 3, 4)
    dice = 1 - (2 * (p * truth).sum(axes) + 1) / ((p.square() + truth.square()).sum(axes) + 1)
    bce = F.binary_cross_entropy_with_logits(pred[:, :, :2], truth, weight=0.48 + 8 * truth)
    w = y[:, :, :1].square()
    regression = F.smooth_l1_loss(pred[:, :, 2:], y[:, :, 2:], beta=0.15, reduction="none")
    return bce + 0.47 * dice.mean() + 2.5 * (w * regression).sum() / (4 * w.sum() + 1)


def train(steps, batch):
    torch.manual_seed(39431)
    torch.set_num_threads(3)
    rng = np.random.default_rng(39431)
    xs, ys, rows = [], [], []
    for tile, s in sorted(read(OUT / "development.json").items()):
        xfile = parent.WORK / (tile + ".npz")
        yfile = WORK / (tile + "-votes.npy")
        spans = WORK / (tile + "-spans.json")
        assert (digest(xfile), digest(yfile), digest(spans)) == (
            s["parent"],
            s["targets"],
            s["spans"],
        )
        with np.load(xfile) as arr:
            xs.append(arr["x"])
        ys.append(np.load(yfile))
        rows.extend(read(spans))
    x = torch.from_numpy(np.concatenate(xs)).permute(0, 3, 1, 2)
    y = torch.from_numpy(np.concatenate(ys))
    del xs, ys
    assert len({r["id"] for r in rows}) == len(rows)
    valid = np.array(
        [int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16) % 9 == 0 for r in rows]
    )
    wings = np.array([r["smallJoins"] for r in rows])
    valley = np.array([r["valleys"] for r in rows])
    groups = [
        np.flatnonzero(~valid & cond)
        for cond in (wings > 0, (valley > 0) & (wings == 0), valley == 0)
    ]
    dev = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    def data(ids):
        yy = y[ids].to(dev, dtype=torch.float32)
        yy[:, :, :2] /= 127
        yy[:, :, 2:] /= 64
        return x[ids].to(dev, dtype=torch.float32) / 255, yy

    net = LineField()
    net.load_state_dict(torch.load(parent.WORK / "best.pt", weights_only=True, map_location="cpu"))
    net.eval()
    check = x[:1].float() / 255
    with torch.no_grad():
        np.testing.assert_allclose(
            net(check).numpy(),
            field.registered()[0].run(None, {"roof": check.numpy()})[0],
            atol=0.001,
            rtol=0.001,
        )
    old = net.head
    net.head = nn.Conv2d(16, 12, 1)
    with torch.no_grad():
        net.head.weight.mul_(0.12)
        net.head.bias.zero_()
        for ix, channel in [(0, 2), (6, 0)]:
            net.head.weight[ix] = old.weight[channel]
            net.head.bias[ix] = old.bias[channel]
            net.head.weight[ix + 1] = old.weight[channel]
            net.head.bias[ix + 1] = old.bias[channel] - 1
    net.to(dev).train()
    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in net.named_parameters() if not n.startswith("head.")]},
            {"params": net.head.parameters()},
        ],
        weight_decay=0.0004,
    )
    val = np.flatnonzero(valid)
    best = np.inf
    log = []
    counts = dict(
        fit=int((~valid).sum()),
        validation=len(val),
        fitWingRoofs=len(groups[0]),
        fitWingValleys=int(wings[~valid].sum()),
        fitOtherValleyRoofs=len(groups[1]),
        fitControls=len(groups[2]),
    )
    print(counts, dev, flush=True)
    for i in range(steps):
        scale = min(1, (i + 1) / 25) * (0.12 + 0.88 * (1 + math.cos(math.pi * i / steps)) / 2)
        for group, base in zip(opt.param_groups, (0.00075, 0.0017), strict=True):
            group["lr"] = scale * base
        ids = np.concatenate(
            [
                rng.choice(group, n)
                for group, n in zip(
                    groups,
                    [batch * 2 // 5, batch // 5, batch - batch * 2 // 5 - batch // 5],
                    strict=True,
                )
            ]
        )
        xx, yy = orient(*data(ids), int(rng.integers(4)), rng.random() < 0.5)
        # Cast broad brightness changes and straight shadows without changing the survey geometry.
        xx = xx.clone()
        rgb = xx[:, :3]
        if rng.random() < 0.45:
            scale = float(rng.uniform(0.5, 0.88))
            rgb = F.interpolate(
                F.interpolate(rgb, scale_factor=scale, mode="bilinear", align_corners=False),
                size=xx.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        gain = torch.rand((batch, 3, 1, 1), device=dev) * 0.55 + 0.73
        if rng.random() < 0.6:
            grid = torch.linspace(-1, 1, xx.shape[-1], device=dev)
            coeff = torch.rand((3, batch, 1, 1), device=dev) * 2 - 1
            side = grid[None, None, :] * coeff[0] + grid[None, :, None] * coeff[1] + 0.75 * coeff[2]
            rgb = rgb * (
                1
                - torch.sigmoid(25 * side[:, None])
                * (0.2 + 0.4 * torch.rand((batch, 1, 1, 1), device=dev))
            )
        xx[:, :3] = (rgb * gain).clamp(0, 1)
        opt.zero_grad(set_to_none=True)
        loss = cost(net(xx), yy)
        loss.backward()
        opt.step()
        if (i + 1) % 150 == 0 or i + 1 == steps:
            net.eval()
            with torch.inference_mode():
                metric = np.mean(
                    [
                        float(cost(net(a), b))
                        for a, b in (
                            data(chunk)
                            for chunk in np.array_split(val, math.ceil(len(val) / batch))
                        )
                    ]
                )
            log.append(dict(step=i + 1, loss=float(metric)))
            print(i + 1, round(metric, 5), flush=True)
            if metric < best:
                best = metric
                torch.save(
                    {k: t.detach().cpu() for k, t in net.state_dict().items()}, WORK / "endpoint.pt"
                )
            net.train()
    net.cpu().eval()
    net.load_state_dict(torch.load(WORK / "endpoint.pt", map_location="cpu", weights_only=True))
    path = WORK / "endpoint.onnx"
    torch.onnx.export(
        net,
        check,
        path,
        input_names=["roof"],
        output_names=["votes"],
        opset_version=17,
        dynamo=False,
    )
    with torch.inference_mode():
        np.testing.assert_allclose(
            net(check).numpy(),
            field._session(path, digest(path)).run(None, {"roof": check.numpy()})[0],
            atol=0.0005,
            rtol=0.0005,
        )
    write(
        OUT / "training.json",
        dict(
            **counts,
            seed=39431,
            steps=steps,
            batch=batch,
            weights=digest(path),
            source=digest(OUT / "development.json"),
            parent=field.registered()[1]["weights"],
            loss=log,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--steps", type=int, default=1800)
    cli.add_argument("--batch", type=int, default=24)
    args = cli.parse_args()
    train(args.steps, args.batch)
