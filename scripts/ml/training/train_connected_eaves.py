"""Train connected surface and eave masks on independent buildings with displaced locators."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from shapely import Polygon
from shapely.geometry import shape

from .. import roof_connected_eaves as m
from . import level_eave_realign as base
from .reserve_connected_eaves import (
    OUT,
    SEED,
    SPLIT,
    WORK,
    archive,
    check,
    data,
    digest,
    read,
    save,
)

FIT = OUT / "training.json"
WEIGHTS = WORK / "connected.pt"
BATCH = 32
EPOCHS = 8


def pack(item):
    x, y = item["input"], item["reference"]
    p = Polygon(x["eave"]["ring"], x["eave"]["holes"])
    rgb = np.asarray(archive.bank.image(x))
    angle, _ = m.axis(p)
    a = m.matrix(p, angle)
    full = m.mask(m.warp(p, a), (m.SIZE,) * 2)
    top = full
    if y["levelCount"] > 1:
        top = base.raster(m.warp(shape(y["levels"][0]["outline"]), a), full.shape) & full
    return np.dstack([m.photo(rgb, a), full, top])


def batch(item):
    img, seed = item
    rng = np.random.default_rng(seed)
    k = int(rng.integers(4))
    if rng.random() < 0.5:
        img = img[:, ::-1]
    img = np.ascontiguousarray(np.rot90(img, k))
    a = cv2.getRotationMatrix2D((71.5, 71.5), rng.normal(0, 1.1), rng.uniform(0.93, 1.065))
    a[:, 2] += rng.uniform(-5, 5, 2)
    rgb = m.photo(img[:, :, :3], a)
    truth = cv2.warpAffine(img[:, :, 3:], a, (m.SIZE, m.SIZE), flags=cv2.INTER_NEAREST)
    p = truth[:, :, 0].copy()
    j = rng.integers(8)
    if j < 2:
        # A prior can include the lower cover, omit it or join a genuine recess.
        p = (
            truth[:, :, 1].copy()
            if j == 0 and truth[:, :, 1].sum() > 0.55 * p.sum()
            else base.examples.distort(p, rng, "hull")
        )
    elif j < 6:
        # Move the two incident sides together without distorting the aerial.
        q = p.copy()
        u, v = rng.integers(28, 107, 2)
        q[:u, :v] = np.roll(q, tuple(rng.integers(-16, 16, 2)), axis=(0, 1))[:u, :v]
        p = q
    if rng.random() < 0.6:
        p = base.examples.distort(p, rng, rng.choice(["add", "notch", "rough"]))
    if j != 7:
        delta = rng.uniform(-8, 8, 2)
        p = cv2.warpAffine(
            p, np.column_stack([np.eye(2), delta]), p.shape[::-1], flags=cv2.INTER_NEAREST
        )
    if rng.random() < 0.4:
        rgb = cv2.GaussianBlur(rgb, (5, 5), rng.uniform(0.5, 1.5))
    rgb = cv2.convertScaleAbs(rgb, alpha=rng.uniform(0.78, 1.22), beta=rng.uniform(-12, 12))
    return m.cue(rgb, p), truth.transpose(2, 0, 1).astype("f")


def get_samples(group, pool):
    if group not in ("train", "calibration"):
        raise ValueError("Only development views")
    rows = data(group)
    chosen = read(base.SEAL)["groups"][group]["indices"]
    return list(pool.map(pack, [rows[i] for i in chosen]))


def load():
    for f, h in read(FIT)["files"].items():
        if digest(Path(f)) != h:
            raise ValueError(f)
    net = m.contour_net()
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return net.eval().to(base.route.fit.device(), memory_format=torch.channels_last)


def train():
    check()
    if WEIGHTS.exists() or FIT.exists():
        raise FileExistsError(WEIGHTS)
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    net = m.contour_net()
    weights = base.load().cpu().state_dict()
    initial = net.state_dict()
    for key in weights:
        if weights[key].shape == initial[key].shape:
            initial[key].copy_(weights[key])
        else:
            initial[key][:2].copy_(weights[key])
    net.load_state_dict(initial)
    net = net.to(base.route.fit.device(), memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0014, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00011)
    rng = np.random.default_rng(SEED)
    start = time.time()
    history = []
    best = 1.0e6
    with ThreadPoolExecutor(5) as pool:
        samples = get_samples("train", pool)
        val = get_samples("calibration", pool)
        print(len(samples), len(val), base.route.fit.device())

        def blocks(rows, indices, s):
            for i in range(0, len(indices), BATCH):
                jobs = ((rows[j], s + int(j)) for j in indices[i : i + BATCH])
                yield tuple(map(base.tensor, zip(*pool.map(batch, jobs), strict=True)))

        test = list(blocks(val, range(len(val)), SEED + 100000))
        for epoch in range(EPOCHS):
            net.train()
            for x, y in blocks(samples, rng.permutation(len(samples)), SEED + epoch * 2000):
                opt.zero_grad(set_to_none=True)
                loss = m.objective(net(x), y)
                loss.backward()
                opt.step()
            schedule.step()
            net.eval()
            with torch.no_grad():
                scores = []
                for x, y in test:
                    z = net(x)
                    h = (z[:, :2] > 0).float()
                    iou = (h * y).sum((2, 3)) / torch.maximum(h, y).sum((2, 3)).clamp_min(1)
                    scores.append(
                        torch.stack([m.objective(z, y), *iou.mean(0).unbind()]) * len(x)
                    )
                v = (torch.stack(scores).sum(0) / len(val)).cpu().tolist()
                print(epoch + 1, np.round(v, 4), round(time.time() - start))
                history.append(v)
                if v[0] < best:
                    best = v[0]
                    bestepoch = epoch + 1
                    torch.save(net.state_dict(), WEIGHTS)
    save(
        FIT,
        dict(
            training=len(samples),
            calibration=len(val),
            best=bestepoch,
            lossFullTop=history,
            files={
                str(f): digest(f)
                for f in [
                    base.REPORT,
                    base.SEAL,
                    WEIGHTS,
                    SPLIT,
                    Path(m.__file__),
                    Path(__file__),
                ]
            },
        ),
    )


if __name__ == "__main__":
    train()
