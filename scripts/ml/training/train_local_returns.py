"""Transfer the two-surface network to independent, interpreted Vicmap levels."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from shapely.geometry import shape

from .. import roof_local_returns as m
from . import train_connected_eaves as parent
from .annotate_local_returns import LABELS
from .reserve_local_returns import OUT, SEED, SPLIT, WORK, check, digest, read, save

FIT = OUT / "training.json"
WEIGHTS = WORK / "local.pt"
BATCH = 24
EPOCHS = 18
REPEATS = 8


def examples(role):
    info = read(LABELS)
    for f, h in info["files"].items():
        if digest(Path(f)) != h:
            raise ValueError(f)
    sources = read(SPLIT)["rows"]
    for k, r in info["rows"].items():
        if r["role"] != role or not r["eligible"]:
            continue
        source = sources[r["source"]]
        if source["sha"] != r["sha"]:
            raise ValueError(k)
        with Image.open(source["photo"]) as img:
            rgb = np.asarray(img.convert("RGB"))
        yield k, r, rgb, source["g"]


def pack(row):
    k, r, rgb, g = row
    p = shape(r["full"])
    t, _ = m.core.axis(p)
    a = m.core.matrix(p, t)
    size = (m.core.SIZE,) * 2
    targets = []
    dots = []
    for surface in ("full", "primary"):
        z = m.core.warp(shape(r[surface]), a)
        targets.append(m.core.mask(z, size))
        points = [np.zeros(size, np.uint8) for _ in range(2)]
        for corner in r[surface + "Corners"]:
            center = np.rint(a @ [*corner["point"], 1]).astype(int)
            cv2.circle(points[int(corner["setback"])], tuple(center), 2, 1, -1)
        dots += points
    return np.dstack([m.core.photo(rgb, a), *targets, *dots])


def load():
    for f, h in read(FIT)["files"].items():
        if digest(Path(f)) != h:
            raise ValueError(f)
    model = m.network()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.eval().to(parent.base.route.fit.device(), memory_format=torch.channels_last)


def blocks(pool, samples, indices, seed):
    for pos in range(0, len(indices), BATCH):
        jobs = ((samples[i % len(samples)], seed + int(i)) for i in indices[pos : pos + BATCH])
        yield tuple(map(parent.base.tensor, zip(*pool.map(parent.batch, jobs), strict=True)))


@torch.no_grad()
def measure(net, rows):
    net.eval()
    scores = []
    for x, y in rows:
        z = net(x)
        h = (z[:, :2] > 0).float()
        masked = y[:, :2]
        iou = (h * masked).sum((2, 3)) / torch.maximum(h, masked).sum((2, 3)).clamp_min(1)
        scores.append(torch.stack([m.loss(z, y), *iou.mean(0).unbind()]) * len(x))
    return (torch.stack(scores).sum(0) / sum(len(x) for x, y in rows)).cpu().tolist()


def train():
    check()
    if WEIGHTS.exists() or FIT.exists():
        raise FileExistsError(WEIGHTS)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    net = m.network(parent.load())
    dev = parent.base.route.fit.device()
    net = net.to(dev, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        [
            dict(params=net.end.parameters(), lr=0.004),
            dict(
                params=[p for n, p in net.named_parameters() if not n.startswith("end.")],
                lr=0.00048,
            ),
        ],
        weight_decay=0.001,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00008)
    rng = np.random.default_rng(SEED)
    samples = list(map(pack, examples("train")))
    val = list(map(pack, examples("calibration")))
    print(dev, len(samples), len(val))
    start = time.time()
    history = []
    best = float("inf")
    with ThreadPoolExecutor(4) as pool:
        test = list(blocks(pool, val, range(len(val) * 4), SEED + 100000))
        history.append(measure(net, test))
        print(0, history[-1])
        for epoch in range(EPOCHS):
            net.train()
            for x, y in blocks(
                pool, samples, rng.permutation(len(samples) * REPEATS), SEED + epoch * 3000
            ):
                opt.zero_grad(set_to_none=True)
                objective = m.loss(net(x), y)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            schedule.step()
            v = measure(net, test)
            print(epoch + 1, np.round(v, 4), round(time.time() - start))
            history.append(v)
            if v[0] < best:
                bestepoch = epoch + 1
                best = v[0]
                torch.save(net.state_dict(), WEIGHTS)
    save(
        FIT,
        dict(
            training=len(samples),
            calibration=len(val),
            best=bestepoch,
            lossFullPrimary=history,
            viewsPerEpoch=REPEATS,
            seed=SEED,
            files={
                str(f): digest(f)
                for f in [
                    LABELS,
                    SPLIT,
                    WEIGHTS,
                    Path(__file__),
                    Path(m.__file__),
                    parent.FIT,
                    Path(parent.__file__),
                ]
            },
        ),
    )


if __name__ == "__main__":
    train()
