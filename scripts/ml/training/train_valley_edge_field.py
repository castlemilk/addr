"""Fit the two physical endpoints and the complete crease, with extra weight on the missing routes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .. import direct_valleys as source
from .. import valley_edge_field as field
from ..scene_training import atomic_json
from . import valley_edge_data as data
from .train_direct_valleys import ValleyNet

STAGES = ("fold0", "fold1", "all")


def tile_group(tile):
    return int(tile in ("2598-1198", "2600-1198"))


def model_path(stage):
    return (
        data.roster.WORK / (stage + ".onnx")
        if stage != "all"
        else source.REGISTRATION.with_name("valley-edge-junction-v36.onnx")
    )


def labels(row, hard_negatives=True):
    yy, xx = np.mgrid[: field.GRID, : field.GRID].astype(np.float32)
    xy = np.stack([xx, yy], axis=-1)
    t = np.zeros((12, field.GRID, field.GRID), np.float32)
    best = np.full_like(xx, np.inf)
    for record in row["valleys"]:
        p = (np.asarray(record["points"]) - 0.5) / 2
        center = p.mean(0)
        u = p[1] - p[0]
        length = np.linalg.norm(u)
        if length < 0.1:
            continue
        u /= length
        proj = np.clip((xy - p[0]) @ u, 0, length)
        d2 = ((xy - p[0] - proj[..., None] * u) ** 2).sum(-1)
        heat = np.exp(-d2 / (2 * 0.78**2))
        t[0] = np.maximum(t[0], heat)
        t[4] = np.maximum(t[4], np.exp(-((xy - center) ** 2).sum(-1) / (2 * 0.85**2)))
        for q, edge in zip(p, record["edge"], strict=True):
            ch = 1 if edge <= 0.55 else 2
            t[ch] = np.maximum(t[ch], np.exp(-((xy - q) ** 2).sum(-1) / (2 * 0.8**2)))
        near = d2 < best
        t[5:7, near] = ((center - xy[near]) / field.VECTOR_SCALE).T
        t[7, near] = length * (u[0] ** 2 - u[1] ** 2) / (2 * field.VECTOR_SCALE)
        t[8, near] = length * u[0] * u[1] / field.VECTOR_SCALE
        t[9, near] = heat[near]
        if record["hard"]:
            t[10] = np.maximum(t[10], np.maximum(heat, np.exp(-((xy - center) ** 2).sum(-1) / 3)))
        best = np.minimum(best, d2)
    for q in np.asarray(row["creases"]).reshape(-1, 2):
        t[3] = np.maximum(t[3], np.exp(-((xy - (q - 0.5) / 2) ** 2).sum(-1) / (2 * 0.8**2)))
    if hard_negatives:
        for line in row["creases"]:
            p = (np.asarray(line) - 0.5) / 2
            v = p[1] - p[0]
            pos = np.clip(((xy - p[0]) @ v) / max(v @ v, 1.0e-6), 0, 1)
            d2 = ((xy - (p[0] + pos[..., None] * v)) ** 2).sum(-1)
            t[11] = np.maximum(t[11], np.exp(-d2 / (2 * 1.2**2)) * (1 - t[0]) ** 2)
    return t


def init(warm_start):
    m = ValleyNet()
    if warm_start:
        cfg = json.loads(source.REGISTRATION.read_bytes())
        weights = source.REGISTRATION.with_name(cfg["trainingFile"])
        if data.fit.digest(weights) != cfg["trainingCheckpointSha256"]:
            raise ValueError("Encoder registration changed")
        m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["state"])
    m.head = nn.Sequential(nn.Conv2d(28, 36, 3, padding=1), nn.ReLU(), nn.Conv2d(36, 9, 1))
    with torch.no_grad():
        m.head[-1].bias[:5].fill_(-2.5)
    return m


def batch(x, y, idx, rng, device, train=True):
    z = torch.as_tensor(x[idx], device=device).permute(0, 3, 1, 2).float() / 255
    v = torch.as_tensor(y[idx], device=device).float()
    if train:
        if rng.random() < 0.5:
            z = z.transpose(2, 3)
            v = v.transpose(2, 3)[:, [0, 1, 2, 3, 4, 6, 5, 7, 8, 9, 10, 11]]
            v[:, 7] *= -1
        for axis, i in ((3, 5), (2, 6)):
            if rng.random() < 0.5:
                z = z.flip((axis,))
                v = v.flip((axis,))
                v[:, i] *= -1
                v[:, 8] *= -1
        scale = torch.as_tensor(
            rng.uniform(0.78, 1.23, (len(idx), 1, 1, 1)), device=device, dtype=z.dtype
        )
        offset = torch.as_tensor(
            rng.uniform(-0.09, 0.09, (len(idx), 3, 1, 1)), device=device, dtype=z.dtype
        )
        z[:, :3] = torch.clamp(z[:, :3] * scale + offset, 0, 1)
    z[:, :3] = (z[:, :3] - 0.45) / 0.25
    return z, v


def loss(pred, y, mask, hard_negatives):
    mask = F.max_pool2d(mask, 5, stride=2, padding=2)
    weight = mask * (1 + 1.75 * y[:, 10:11])
    t = y[:, :5]
    p = pred[:, :5]
    pos = t * F.softplus(-p) * (1 - p.sigmoid()) ** 1.5
    neg = (1 - t) ** 3 * F.softplus(p) * p.sigmoid() ** 1.5
    pos = (pos * weight).sum((0, 2, 3)) / (t * weight).sum((0, 2, 3)).clamp_min(1)
    if hard_negatives:
        # Suppress the false responses most apt to survive the roof-wide maximum,
        # with extra attention to measured ridges and hips that look like valleys.
        negatives = weight * (1 + 4 * y[:, 11:12]) * (1 - t) ** 2
        hard = (neg * negatives).flatten(2).topk(56, dim=-1).values.mean((0, 2))
    else:
        hard = 0
    neg = (neg * weight).sum((0, 2, 3)) / weight.sum().clamp_min(1)
    heat = ((pos + 4 * neg + 0.9 * hard) * p.new_tensor([1, 0.8, 0.8, 0.35, 0.55])).sum()
    w = (y[:, 9:10] ** 2) * weight
    diff = F.smooth_l1_loss(pred[:, 5:9], y[:, 5:9], reduction="none", beta=0.12)
    return heat + 2.7 * (diff * w).sum() / (4 * w.sum().clamp_min(1))


def train(stage, steps, directory, warm_start):
    torch.set_num_threads(3)
    seed = 3617 + STAGES.index(stage)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    x, rows = data.read("train")
    train_rows = np.array(
        [i for i, r in enumerate(rows) if stage == "all" or tile_group(r["tile"]) != int(stage[-1])]
    )
    positives = np.array([i for i in train_rows if rows[i]["valleys"]])
    hard = np.array([i for i in train_rows if any(q["hard"] for q in rows[i]["valleys"])])
    y = np.stack([labels(r, not warm_start) for r in rows]).astype(np.float16)
    m = init(warm_start).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0007, weight_decay=0.006)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00010)
    losses = []
    seen = set()
    # A complete shuffled pass through the hard roofs is guaranteed before resampling them.
    hard_order = np.resize(rng.permutation(hard), steps * 6).reshape(steps, 6)
    for n in range(steps):
        idx = np.r_[hard_order[n], rng.choice(positives, 7), rng.choice(train_rows, 7)]
        seen.update(idx)
        rgb, target = batch(x, y, idx, rng, device)
        z = m(rgb)
        value = loss(z, target, rgb[:, 3:4], not warm_start)
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 4)
        opt.step()
        schedule.step()
        if n % 100 == 0 or n == steps - 1:
            losses.append(round(float(value.detach().cpu()), 5))
            print(stage, n + 1, losses[-1], flush=True)
    if not set(hard).issubset(seen):
        raise ValueError("A hard roof did not contribute to fitting")
    m = m.cpu().eval()
    dest = directory / (stage + ".onnx") if directory else model_path(stage)
    dummy = torch.zeros(3, 4, source.SIDE, source.SIDE)
    torch.onnx.export(
        m,
        dummy,
        str(dest),
        input_names=["roof"],
        output_names=["endpoints"],
        dynamic_axes={"roof": {0: "batch"}, "endpoints": {0: "batch"}},
        opset_version=17,
        dynamo=False,
        external_data=False,
    )
    from ..direct_valley_inference import session

    sample = source.inputs(x[train_rows[:5]])
    with torch.no_grad():
        expected = m(torch.from_numpy(sample)).numpy()
    actual = session(dest).run(None, {"roof": sample})[0]
    if not np.allclose(expected, actual, atol=1e-4, rtol=1e-4):
        raise ValueError("Exported endpoint field differs")
    summary = dict(
        initialization="v8 encoder" if warm_start else "random",
        seed=seed,
        steps=steps,
        trainingRoofs=len(train_rows),
        hardRoofs=len(hard),
        hardTargets=sum(q["hard"] for i in train_rows for q in rows[i]["valleys"]),
        tiles=sorted({rows[i]["tile"] for i in train_rows}),
        hash=hashlib.sha256(dest.read_bytes()).hexdigest(),
        loss=losses,
    )
    atomic_json((directory or data.WORK) / (stage + "-fit.json"), summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int)
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--warm-start", action=argparse.BooleanOptionalAction, default=None)
    a = p.parse_args()
    if (data.OUT / "drawing-seal.json").exists():
        raise ValueError("A comparison has already been sealed")
    if a.output_dir:
        a.output_dir.mkdir(parents=True, exist_ok=True)
    for name in (a.stage,) if a.stage else STAGES:
        warm_start = (name == "all") if a.warm_start is None else a.warm_start
        train(name, a.steps or (520 if warm_start else 1500), a.output_dir, warm_start)
