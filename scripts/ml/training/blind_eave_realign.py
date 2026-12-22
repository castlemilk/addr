"""Train with a centre cue that cannot disclose the suspect eaves or corners."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from . import level_eave_realign as net
from .reserve_eave_realign import OUT, SEED, WORK, check, data, digest, read, save

WEIGHTS = WORK / "centre.pt"
REPORT = OUT / "centre.json"
SIZE = 128
EPOCHS = 7
BATCH = 32
Y, X = np.indices((SIZE, SIZE), dtype="f")


def centre(x, y, width):
    return np.clip((width - np.hypot(X - x, Y - y)) / 19.0, -1, 1).astype("f")


def input_tensor(rgb, xy=(63.5, 63.5), scale=1.0):
    return (
        np.dstack(((rgb.astype("f") - 116) / 65.0, centre(*xy, scale * SIZE * 0.244)))
        .transpose(2, 0, 1)
        .copy()
    )


def augment(job):
    (img, _g), seed = job
    rng = np.random.default_rng(seed)
    if rng.random() < 0.5:
        img = img[:, ::-1]
    img = np.ascontiguousarray(np.rot90(img, int(rng.integers(4))))
    theta = rng.uniform(-23, 23)
    scale = rng.uniform(0.89, 1.11)
    m = cv2.getRotationMatrix2D((71.5, 71.5), theta, scale * SIZE / net.SIZE)
    shift = rng.uniform(-5, 5, 2)
    m[:, 2] += shift - 8
    rgb = net.net.warp(img[:, :, :3], m, SIZE)
    y = cv2.warpAffine(img[:, :, 3:], m, (SIZE, SIZE), flags=cv2.INTER_NEAREST)
    if rng.random() < 0.38:
        rgb = cv2.GaussianBlur(rgb, (5, 5), rng.uniform(0.45, 1.45))
    rgb = cv2.convertScaleAbs(rgb, alpha=rng.uniform(0.76, 1.21), beta=rng.uniform(-10, 10))
    x = input_tensor(rgb, 63.5 + shift + rng.normal(0, 3, 2), scale * rng.uniform(0.86, 1.14))
    return x, y.transpose(2, 0, 1).astype("f")


def load():
    for file, h in read(REPORT)["files"].items():
        if h != digest(Path(file)):
            raise ValueError("Drift " + file)
    model = net.net.Extent()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.eval().to(net.route.fit.device(), memory_format=torch.channels_last)


def main():
    check()
    if WEIGHTS.exists() or REPORT.exists():
        raise FileExistsError(WEIGHTS)
    torch.manual_seed(SEED + 1)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    model = net.load()
    rng = np.random.default_rng(SEED + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00135, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=0.0001)
    history = []
    start = time.time()
    best = 1e9
    with ThreadPoolExecutor(6) as pool:
        rows = data("train")
        indices = set(read(net.SEAL)["groups"]["train"]["indices"])
        indices.update(int(x) for x in rng.permutation(len(rows))[:1470])
        train = list(pool.map(net.chip, [rows[i] for i in sorted(indices)]))
        val = net.samples("calibration", pool)
        print("train", len(train), "validate", len(val))

        def batch(jobs):
            return tuple(map(net.tensor, zip(*pool.map(augment, jobs), strict=True)))

        test = [
            batch((a, SEED + 95000 + i + j) for j, a in enumerate(val[i : i + BATCH]))
            for i in range(0, len(val), BATCH)
        ]
        for epoch in range(EPOCHS):
            order = rng.permutation(len(train))
            model.train()
            for i in range(0, len(order), BATCH):
                x, y = batch(
                    (train[j], SEED + 100000 + epoch * 10000 + int(j))
                    for j in order[i : i + BATCH]
                )
                optimizer.zero_grad(set_to_none=True)
                loss = net.objective(model(x), y)
                loss.backward()
                optimizer.step()
            schedule.step()
            model.eval()
            with torch.no_grad():
                scores = []
                for x, y in test:
                    z = model(x)
                    binary = (z > 0).float()
                    iou = (binary * y).sum((2, 3)) / torch.maximum(binary, y).sum(
                        (2, 3)
                    ).clamp_min(1)
                    scores.append(
                        torch.stack([net.objective(z, y), *iou.mean(0).unbind()]) * len(x)
                    )
                s = (torch.stack(scores).sum(0) / len(val)).cpu().tolist()
                print(epoch + 1, np.round(s, 4), round(time.time() - start, 2))
                history.append(s)
                if s[0] < best:
                    best = s[0]
                    best_epoch = epoch + 1
                    torch.save(model.state_dict(), WEIGHTS)
    save(
        REPORT,
        dict(
            train=len(train),
            indices=sorted(indices),
            calibration=len(val),
            best=best_epoch,
            lossFullTop=history,
            files={
                str(f): digest(f)
                for f in [net.REPORT, WEIGHTS, Path(__file__), Path(net.__file__)]
            },
        ),
    )


if __name__ == "__main__":
    main()
