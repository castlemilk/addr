"""Teach a second visual check to separate completed valleys from hips, shadows and short strokes."""

import argparse

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .. import valley_edge_junction as routes
from .. import valley_section_verifier as section
from ..scene_training import atomic_json
from . import fit_valley_edge_routes as fit
from . import valley_edge_data as data
from .prepare_parallel_folds import saved

WEIGHTS = routes.CARD.with_name("valley-edge-sections-v36.onnx")


def examples():
    x, rows = data.read("train")
    rng = np.random.default_rng(361123)
    pairs, targets, weights, pools = [], [], [], []
    learned = {}
    for job in data.jobs():
        if job[0] == "train":
            path, _ = fit.cache_path(job)
            for q in saved(path.with_suffix(".json.gz")):
                learned[q["id"]] = q["options"]
    hard = 0
    for chip, r in zip(x, rows, strict=True):
        gm = r["metres"]
        truths = np.array([q["points"] for q in r["valleys"]]).reshape(-1, 2, 2)
        items = [q["points"] for q in r["lines"]]
        items.extend(r["creases"])
        opts = learned[r["id"]]
        # Sample both strongly proposed and diverse alternatives on the original roof.
        sel = rng.choice(len(opts), min(32, len(opts)), replace=False)
        items.extend(
            opts[i]["points"]
            for i in np.unique(np.r_[np.arange(min(8, len(opts))), sel]).astype(int)
        )
        for q, line in zip(r["valleys"], truths, strict=True):
            hard += q["hard"]
            v = line[1] - line[0]
            length = np.linalg.norm(v)
            if length < 0.05:
                continue
            u = v / length
            n = np.array([-u[1], u[0]])
            items.append(line)
            for k in range(29 if q["hard"] else 18):
                if k % 4 == 0:
                    # Wrong side of the gutter or an apparent parallel crest.
                    mid = line.mean(0) + n * rng.uniform(0.36, 1.4) * rng.choice([-1, 1]) / gm
                    width = length * rng.uniform(0.65, 1.35)
                    twist = rng.normal(0, 0.10)
                else:
                    mid = line.mean(0) + n * rng.normal(0, 0.12) / gm + u * rng.normal(0, 0.16) / gm
                    width = length * (
                        rng.uniform(0.87, 1.11) if k % 4 == 1 else rng.uniform(0.41, 1.66)
                    )
                    twist = rng.normal(0, 0.065)
                oriented = u * np.cos(twist) + n * np.sin(twist)
                items.append([mid - width / 2 * oriented, mid + width / 2 * oriented])
        if not items:
            continue
        lines = np.array(items, float)
        valid = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1) * gm >= 0.6
        lines = lines[valid]
        if not len(lines):
            continue
        rates = fit.agreement(truths * gm, lines * gm).max(0, initial=0)
        y = np.stack([rates > 0, rates >= 0.90], axis=1)
        pairs.append(section.patches(chip, lines, gm))
        targets.append(y)
        weights.extend([1 / max(1, len(lines) / 65) ** 0.35] * len(lines))
        pools.append(r["id"])
    if hard != 1191:
        raise ValueError("Missing a measured hard route")
    return np.concatenate(pairs), np.concatenate(targets), np.asarray(weights), len(pools)


class Sections(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for i, o in ((8, 24), (24, 40), (40, 56)):
            layers.extend(
                (
                    nn.Conv2d(i, o, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(o),
                    nn.ReLU(),
                    nn.Conv2d(o, o, 3, padding=1, bias=False),
                    nn.BatchNorm2d(o),
                    nn.ReLU(),
                )
            )
        self.f = nn.Sequential(
            *layers,
            nn.Flatten(),
            nn.Linear(56 * 3 * 5, 64),
            nn.ReLU(),
            nn.Dropout(0.18),
            nn.Linear(64, 2),
        )

    def forward(self, z):
        return self.f(z)


def train(steps):
    torch.manual_seed(361501)
    rng = np.random.default_rng(361501)
    x, y, w, n = examples()
    groups = [np.flatnonzero(~y[:, 0]), np.flatnonzero(y[:, 0] & ~y[:, 1]), np.flatnonzero(y[:, 1])]
    print("patches", len(x), "groups", list(map(len, groups)), "roofs", n, flush=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = Sections().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0012, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00010)
    for k in range(steps):
        idx = np.concatenate(
            [
                rng.choice(arr, num, p=w[arr] / w[arr].sum())
                for arr, num in zip(groups, (46, 16, 18), strict=True)
            ]
        )
        z = torch.as_tensor(x[idx].transpose(0, 3, 1, 2), device=device).float() / 255
        if rng.random() < 0.5:
            z = z.flip((-1,))
        if rng.random() < 0.5:
            z = z.flip((-2,))
        r = torch.as_tensor(rng.uniform(0.78, 1.2, (len(z), 1, 1, 1)), device=device, dtype=z.dtype)
        b = torch.as_tensor(rng.uniform(-0.1, 0.1, (len(z), 3, 1, 1)), device=device, dtype=z.dtype)
        for offset in (0, 4):
            z[:, offset : offset + 3] = (z[:, offset : offset + 3] * r + b).clamp(0, 1)
        t = torch.as_tensor(y[idx], device=device).float()
        loss = F.binary_cross_entropy_with_logits(net(z), t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if k % 200 == 0:
            print(k, round(float(loss.detach().cpu()), 4), flush=True)
    net = net.cpu().eval()
    torch.onnx.export(
        net,
        torch.zeros(4, 8, section.HEIGHT, section.WIDTH),
        str(WEIGHTS),
        input_names=["section"],
        output_names=["quality"],
        dynamic_axes={"section": {0: "batch"}, "quality": {0: "batch"}},
        dynamo=False,
        opset_version=17,
        external_data=False,
    )
    rgb = x[:: max(1, len(x) // 7)].transpose(0, 3, 1, 2).copy().astype(np.float32) / 255
    actual = section.session(WEIGHTS).run(None, {"section": rgb})[0]
    with torch.no_grad():
        assert np.allclose(net(torch.from_numpy(rgb)).numpy(), actual, atol=1e-4, rtol=1e-4)
    atomic_json(
        data.WORK / "sections-fit.json",
        dict(
            steps=steps,
            trainingRoofs=n,
            hardTargets=1191,
            examples=len(x),
            groups=[int(len(v)) for v in groups],
            weights=routes.digest(WEIGHTS),
            trainingCode=routes.digest(__file__),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--steps", type=int, default=1350)
    a = cli.parse_args()
    if (data.OUT / "drawing-seal.json").exists():
        raise ValueError("Already sealed")
    train(a.steps)
