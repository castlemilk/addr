"""Recover whole extents and distinguish the highest surface in the same forward pass."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from shapely.geometry import shape
from torch.nn import functional as F

from . import route_whole_eaves as route
from . import samples_whole_eaves as examples
from .reserve_eave_realign import OUT, SEED, SPLIT, WORK, archive, check, data, digest, read, save
from .sample_eave_realign import SEAL

net = examples.net
WEIGHTS = WORK / "surfaces.pt"
REPORT = OUT / "surfaces.json"
SIZE = 144
BATCH = 32
STEPS = 10


def raster(p, dims):
    if p.geom_type == "Polygon":
        return examples.encode(
            dict(ring=p.exterior.coords, holes=[h.coords for h in p.interiors]), dims
        )
    result = np.zeros(dims[:2], np.uint8)
    for q in p.geoms:
        if q.geom_type == "Polygon":
            result |= raster(q, dims)
    return result


def chip(row):
    x, y = row["input"], row["reference"]
    rgb = np.asarray(archive.bank.image(x))
    mask = examples.encode(x["eave"], rgb.shape)
    top = mask
    if y["levelCount"] > 1:
        top = raster(shape(y["levels"][0]["outline"]), rgb.shape) & mask
        if not np.any(top):
            raise ValueError("No usable top")
    mat = net.window(mask, SIZE)
    layers = cv2.warpAffine(
        np.stack((mask, top), axis=2), mat, (SIZE, SIZE), flags=cv2.INTER_NEAREST
    )
    return np.dstack((net.warp(rgb, mat, SIZE), layers)), x["metresPerPixel"] / mat[0, 0]


def augment(job):
    (arr, g), seed = job
    rng = np.random.default_rng(seed)
    if rng.random() < 0.5:
        arr = arr[:, ::-1]
    arr = np.ascontiguousarray(np.rot90(arr, int(rng.integers(4))))
    y = arr[:, :, 3].copy()
    noisy = examples.distort(
        y,
        rng,
        rng.choice(["intact", "add", "rough", "hull", "notch"], p=[0.51, 0.18, 0.16, 0.08, 0.07]),
    )
    if rng.random() < 0.56:
        v = rng.uniform(-1.45, 1.45, 2) / g
        noisy = cv2.warpAffine(
            noisy, np.column_stack((np.eye(2), v)), (SIZE, SIZE), flags=cv2.INTER_NEAREST
        )
    a = arr[:, :, :3]
    if rng.random() < 0.3:
        a = cv2.GaussianBlur(a, (5, 5), rng.uniform(0.6, 1.4))
    a = cv2.convertScaleAbs(a, alpha=rng.uniform(0.78, 1.25), beta=rng.uniform(-14, 14))
    return net.features(a, noisy), arr[:, :, 3:].transpose(2, 0, 1).astype("f")


def objective(logits, y):
    # Separate unconditional footprint and top surface. Pay extra for ignoring genuine lower covers.
    a = logits.sigmoid()
    lower = (y[:, 0:1] - y[:, 1:2]).clamp_min(0)
    weight = 1 + 3.0 * lower
    bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * weight).mean()
    dice = 1 - ((2 * (a * y).sum((2, 3)) + 1) / ((a + y).sum((2, 3)) + 1)).mean()
    return bce + dice + 0.25 * F.relu(a[:, 1] - a[:, 0]).mean()


def samples(partition, pool):
    if partition not in {"train", "calibration"}:
        raise ValueError(partition)
    rows = data(partition)
    meta = read(SEAL)["groups"][partition]
    batch = [rows[i] for i in meta["indices"] if rows[i]["input"]["id"] not in meta["excluded"]]
    return list(pool.map(chip, batch))


def tensor(values):
    return torch.from_numpy(np.stack(values)).to(route.fit.device())


def main():
    check()
    if WEIGHTS.exists() or REPORT.exists():
        raise FileExistsError(REPORT)
    torch.manual_seed(SEED)
    model = route.load()
    rng = np.random.default_rng(SEED)
    # Reuse the footprint weights. Replace only the signed distance output with the new surface task.
    with torch.no_grad():
        end = model.end[-1]
        end.weight[1].copy_(end.weight[0] * 0.75)
        end.bias[1].copy_(end.bias[0])
    opt = torch.optim.AdamW(model.parameters(), lr=0.0009, weight_decay=0.001)
    report = []
    start = time.time()
    with ThreadPoolExecutor(6) as pool:
        train = samples("train", pool)
        val = samples("calibration", pool)
        print("batches", len(train), len(val), route.fit.device())
        test = []
        for i in range(0, len(val), BATCH):
            x, y = zip(
                *(augment((a, SEED + 75000 + i + k)) for k, a in enumerate(val[i : i + BATCH])),
                strict=True,
            )
            test.append((tensor(x), tensor(y)))
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0001)
        best = 1e10
        for epoch in range(STEPS):
            model.train()
            order = rng.permutation(len(train))
            for i in range(0, len(train) - BATCH + 1, BATCH):
                jobs = ((train[j], SEED + epoch * 10000 + int(j)) for j in order[i : i + BATCH])
                x, y = map(tensor, zip(*pool.map(augment, jobs), strict=True))
                opt.zero_grad(set_to_none=True)
                loss = objective(model(x), y)
                loss.backward()
                opt.step()
            schedule.step()
            model.eval()
            with torch.no_grad():
                values = []
                for x, y in test:
                    z = model(x)
                    a = (z > 0).float()
                    iou = (a * y).sum((2, 3)) / torch.maximum(a, y).sum((2, 3)).clamp_min(1)
                    values.append(torch.stack([objective(z, y), *iou.mean(0).unbind()]) * len(x))
                v = (torch.stack(values).sum(0) / len(val)).cpu().tolist()
                report.append(v)
                print(epoch + 1, np.round(v, 4), round(time.time() - start, 2))
                if v[0] < best:
                    best = v[0]
                    best_epoch = epoch + 1
                    torch.save(model.state_dict(), WEIGHTS)
    save(
        REPORT,
        dict(
            training=len(train),
            calibration=len(val),
            best=best_epoch,
            lossFullTop=report,
            files={
                str(f): digest(f)
                for f in (
                    Path(__file__),
                    SPLIT,
                    SEAL,
                    Path(net.__file__),
                    Path(examples.__file__),
                    route.fit.WEIGHTS,
                    route.OUT / "fit.json",
                    WEIGHTS,
                )
            },
        ),
    )


def load():
    for path, h in read(REPORT)["files"].items():
        if digest(Path(path)) != h:
            raise ValueError(path)
    model = net.Extent()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.eval().to(route.fit.device(), memory_format=torch.channels_last)


if __name__ == "__main__":
    main()
