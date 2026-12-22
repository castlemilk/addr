"""Fit the four-channel terrace field using separate survey roofs and verify its portable export."""

import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import roof_terrace_field as field
from . import terrace_rim_learning as data
from . import terrace_rim_trial as trial
from .small_eave_returns import digest, write


def prepare(row):
    cv2.setNumThreads(1)
    dest = trial.WORK / "field-train" / (row["id"] + ".npz")
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        return
    roof, g, _, _, readers = data.photographed(row)
    x, frame = field.chip(readers, roof, g)
    np.savez_compressed(dest, x=x, y=field.measured_targets(row, frame))


def train():
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(7631)
    rows = list(data.records("train"))
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(prepare, rows, chunksize=3))
    files = [trial.WORK / "field-train" / (r["id"] + ".npz") for r in rows]
    xs = []
    ys = []
    for path in files:
        with np.load(path) as z:
            xs.append(z["x"])
            ys.append(z["y"])
    x = torch.from_numpy(np.stack(xs))
    y = torch.from_numpy(np.stack(ys))
    del xs, ys

    def block(a, b):
        return nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False),
            nn.BatchNorm2d(b),
            nn.ReLU(),
            nn.Conv2d(b, b, 3, padding=1, bias=False),
            nn.BatchNorm2d(b),
            nn.ReLU(),
        )

    class Levels(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = block(9, 16)
            self.b = block(16, 24)
            self.c = block(24, 32)
            self.d = block(32, 48)
            self.bridge = block(48, 64)
            self.u3 = block(64 + 48, 40)
            self.u2 = block(40 + 32, 32)
            self.u1 = block(32 + 24, 24)
            self.u0 = block(24 + 16, 16)
            self.out = nn.Conv2d(16, 4, 1)

        def forward(self, x):
            a = self.a(x)
            b = self.b(F.avg_pool2d(a, 2))
            c = self.c(F.avg_pool2d(b, 2))
            d = self.d(F.avg_pool2d(c, 2))
            out = self.bridge(F.avg_pool2d(d, 2))
            for dec, skip in ((self.u3, d), (self.u2, c), (self.u1, b), (self.u0, a)):
                out = dec(
                    torch.cat([F.interpolate(out, scale_factor=2, mode="nearest"), skip], dim=1)
                )
            return self.out(out)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = Levels().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    batch = 16
    epochs = 30
    loader = DataLoader(
        TensorDataset(x, y),
        batch_size=batch,
        shuffle=True,
        generator=torch.Generator().manual_seed(943),
        num_workers=0,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00018)
    rng = np.random.default_rng(442)
    pw = torch.tensor([6.0, 6.0, 10.0, 2.0], device=device).reshape(1, 4, 1, 1)
    head_weights = torch.tensor([1.0, 1.0, 0.40, 0.45], device=device)
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        for inputs, target in loader:
            inputs = inputs.to(device).float() / 255
            target = target.to(device).float() / 255
            if rng.random() < 0.5:
                inputs = inputs.flip((-1,))
                target = target.flip((-1,))
            if rng.random() < 0.5:
                inputs = inputs.flip((-2,))
                target = target.flip((-2,))
            if rng.random() < 0.5:
                inputs = inputs.transpose(-2, -1)
                target = target[:, [1, 0, 2, 3]].transpose(-2, -1)
            rgb, peer, meta = inputs[:, :3], inputs[:, 3:6], inputs[:, 6:]
            if rng.random() < 0.18:
                peer = rgb
                meta = meta.clone()
                meta[:, 2] = 0
            elif rng.random() < 0.4:
                rgb, peer = peer, rgb

            def adjust(v):
                return (v * float(rng.uniform(0.88, 1.13)) + float(rng.uniform(-0.06, 0.06))).clamp(
                    0, 1
                )

            z = model(torch.cat([adjust(rgb), adjust(peer), meta], dim=1))
            p = z.sigmoid()
            mask = meta[:, :1] * 0.94 + 0.06
            ce = (
                F.binary_cross_entropy_with_logits(z, target, reduction="none", pos_weight=pw)
                * mask
            ).mean((0, 2, 3))
            inter = (p * target * mask).sum((0, 2, 3))
            size = ((p + target) * mask).sum((0, 2, 3))
            loss = (
                (ce + 0.65 * (1 - (2 * inter + 1) / (size + 1))) * head_weights
            ).sum() / head_weights.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach()
        schedule.step()
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(device, epoch + 1, float(loss_sum.cpu()) / len(loader), flush=True)
    model = model.cpu().eval()
    sample = x[:1].float() / 255
    dest = trial.WORK / "terrace-field.onnx"
    torch.onnx.export(
        model,
        sample,
        str(dest),
        opset_version=17,
        dynamo=False,
        input_names=["roof"],
        output_names=["level_logits"],
    )
    net = cv2.dnn.readNetFromONNX(str(dest))
    net.setInput(sample.numpy())
    with torch.no_grad():
        np.testing.assert_allclose(net.forward(), model(sample).numpy(), atol=3e-4, rtol=2e-4)
    write(
        trial.WORK / "field-fit.json",
        dict(
            weights=digest(dest),
            roofs=len(rows),
            epochs=epochs,
            ids=sorted(r["id"] for r in rows),
            parameters=sum(v.numel() for v in model.parameters()),
        ),
    )
    print("exported", digest(dest), flush=True)


if __name__ == "__main__":
    train()
    os._exit(0)
