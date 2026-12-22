"""Fit only the new decoder and the two training-only linear projections. No Fieldwork references."""

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from shapely.geometry import shape

from .. import roof_surface_decoder as m
from .capture_roof_decoder import CACHE, OUT, WEIGHT, WORK, digest, read, verify
from .train_corner_anchors import MARKS, SPLIT
from .train_corner_anchors import verify as splits

SEED = 161226
STATS = WORK / "projection.npz"
FIT = OUT / "fit.json"
SIZE = m.SIZE


def training(role):
    sources = read(SPLIT)["rows"]
    for k, r in read(MARKS)["rows"].items():
        if not r["eligible"] or r["role"] != role:
            continue
        s = sources[r["source"]]
        if s["role"] != role or digest(s["photo"]) != r["sha"]:
            raise ValueError("Wrong partition")
        yield k, r, s


def projection(photos):
    rng = np.random.default_rng(SEED)
    stats = {}
    for i in range(2):
        inputs = []
        for key in sorted(photos):
            with np.load(CACHE / (key + ".npz")) as f:
                grid = f["f" + str(i)].reshape(256, -1).T
                inputs.append(grid[rng.choice(len(grid), 750, replace=False)])
        x = np.vstack(inputs).astype("f")
        mean = x.mean(0)
        val, basis = np.linalg.eigh(np.cov(x.T))
        stats[f"mean{i}"] = mean
        stats[f"proj{i}"] = (basis[:, -16:] / np.sqrt(np.maximum(val[-16:], 1.0e-6))).astype("f")
    with STATS.open("xb") as f:
        np.savez(f, **stats)


def load_stats():
    with np.load(STATS) as s:
        return [(s["mean" + str(i)], s["proj" + str(i)]) for i in range(2)]


def inputs(rgb, key, stats):
    with np.load(CACHE / (key + ".npz")) as f:
        if str(f["source"]) != key or str(f["encoder"]) != WEIGHT:
            raise ValueError("Wrong source")
        latent = m.project(f, stats)
    data = (cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype("f") - 117.0) / 62.0
    return data.transpose(2, 0, 1), latent


def targets(r, w, h):
    full = m.fill(shape(r["full"]), w, h)
    main = m.fill(shape(r["primary"]), w, h)
    side = full * (1 - main)
    edge = cv2.morphologyEx(full, cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8"))
    turns = np.zeros((2, SIZE, SIZE), "f")
    for corner in r["fullCorners"]:
        u = np.rint(m.pixels(corner["point"], w, h)).astype("i")
        cv2.circle(turns[int(corner["setback"])], tuple(u), 1, 1.0, -1)
    for k in range(2):
        turns[k] = cv2.GaussianBlur(turns[k], (9, 9), 1.45)
        turns[k] /= max(1.0e-6, turns[k].max())
    return np.stack([full, main, side, edge, *turns]).astype("f")


def jitter(bits, rng):
    a = rng.uniform(-0.065, 0.065)
    matrix = cv2.getRotationMatrix2D((71.5, 71.5), a * 57.2958, rng.uniform(0.91, 1.1))
    matrix[:, 2] += rng.uniform(-5, 5, 2)
    z = cv2.warpAffine(bits, matrix, (SIZE, SIZE), flags=cv2.INTER_NEAREST)
    chance = rng.random()
    if chance < 0.20:
        z = cv2.fillConvexPoly(z, cv2.convexHull(cv2.findNonZero(z)), 1)
    elif chance < 0.65:
        y, x = rng.choice(
            np.argwhere(cv2.morphologyEx(z, cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8")))
        )
        a, b = rng.integers(4, 17, 2)
        cv2.rectangle(
            z, (int(x - a), int(y - b)), (int(x + a), int(y + b)), int(rng.integers(2)), -1
        )
    return z


def pool(role, stats):
    pool = []
    for _k, r, s in training(role):
        with Image.open(s["photo"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        data, latent = inputs(rgb, r["sha"], stats)
        target = targets(r, rgb.shape[1], rgb.shape[0])
        pool.append((data, latent, target))
    return pool


def batches(items, rng, repeat, device):
    for indexes in np.array_split(
        rng.permutation(np.tile(np.arange(len(items)), repeat)),
        max(1, int(np.ceil(len(items) * repeat / 12))),
    ):
        batch = []
        for j in indexes:
            data, latent, target = items[j]
            mask = jitter(target[0].astype("uint8"), rng)
            perm = int(rng.integers(4))
            flip = rng.choice([1, -1])
            colour = data * rng.uniform(0.89, 1.11) + rng.uniform(-0.18, 0.18)
            batch.append(
                tuple(
                    np.rot90(q[..., ::flip], perm, axes=(-2, -1))
                    for q in (colour, m.spatial(mask), latent, target)
                )
            )
        yield tuple(
            torch.from_numpy(np.stack(z).astype("f")).to(device, memory_format=torch.channels_last)
            for z in zip(*batch, strict=True)
        )


def weight(name):
    return WORK / (name + ".pt")


def train(items, val, with_sam):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    name = "pyramid" if with_sam else "pixels"
    net = m.RoofDecoder(with_sam).to(device, memory_format=torch.channels_last)
    optim = torch.optim.AdamW(net.parameters(), lr=0.0023, weight_decay=0.007)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=24, eta_min=0.00015)
    best = 1.0e9
    metrics = []
    for step in range(24):
        net.train()
        for data, loc, feat, y in batches(items, rng, 6, device):
            optim.zero_grad(set_to_none=True)
            logits = net(data, loc, feat)
            loss = m.objective(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optim.step()
        scheduler.step()
        net.eval()
        with torch.no_grad():
            res = []
            for data, loc, feat, y in batches(val, np.random.default_rng(SEED + 5), 4, device):
                logits = net(data, loc, feat)
                pred = logits[:, :2] > 0
                truth = y[:, :2] > 0.5
                iou = (pred & truth).sum((2, 3)) / (pred | truth).sum((2, 3)).clamp(min=1)
                res.append([m.objective(logits, y).item(), *iou.mean(0).tolist()])
            metric = np.mean(res, axis=0)
        if metric[0] < best:
            best = metric[0]
            chosen = step
            params = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        metrics.append(metric.tolist())
        if step % 4 == 3:
            print(name, step, metric.round(4), flush=True)
    with weight(name).open("xb") as f:
        torch.save(params, f)
    return dict(
        epoch=chosen, calibration=metrics, parameters=sum(p.numel() for p in net.parameters())
    )


def load(name):
    net = m.RoofDecoder(name == "pyramid")
    net.load_state_dict(torch.load(weight(name), map_location="cpu", weights_only=True))
    return net.eval()


def main():
    since = time.monotonic()
    verify()
    splits()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    keys = {r["sha"] for _, r, s in training("train")}
    print("frames", len(keys))
    projection(keys)
    a, b = [pool(role, load_stats()) for role in ("train", "calibration")]
    assert (len(a), len(b)) == (31, 11)
    results = {}
    for name in ["pyramid", "pixels"]:
        results[name] = train(a, b, name == "pyramid")
        load(name)
        print(name, time.monotonic() - since, results[name]["epoch"])
    paths = [
        STATS,
        Path(m.__file__),
        MARKS,
        SPLIT,
        Path(__file__),
        weight("pixels"),
        weight("pyramid"),
    ]
    with FIT.open("x") as f:
        json.dump(
            dict(
                files={str(p): digest(p) for p in paths},
                arms=results,
                seed=SEED,
                photoCount=len(keys),
            ),
            f,
            sort_keys=True,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
