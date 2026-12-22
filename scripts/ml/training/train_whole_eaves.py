"""Fit a whole-roof predictor without local review data."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from .collect_eave_shadow_join import digest, save
from .reserve_whole_eaves import OUT, SEED, SPLIT, WORK, verify
from .samples_whole_eaves import example, net, open_set

BATCH = 32
EPOCHS = 8
WEIGHTS = WORK / "whole.pt"


def device():
    return (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


def batches(pool, samples, order, seed):
    for block in range(0, len(order), 512):
        jobs = ((samples[int(i)], seed + int(i)) for i in order[block : block + 512])
        batch = []
        for pair in pool.map(example, jobs):
            batch.append(pair)
            if len(batch) == BATCH:
                yield tuple(
                    torch.from_numpy(np.stack(b)).to(device()) for b in zip(*batch, strict=True)
                )
                batch = []


def train():
    if (OUT / "fit.json").exists() or (OUT / "freeze.json").exists():
        raise ValueError("Existing fit. Use a separate run.")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    verify()
    tic = time.time()
    train = open_set("train")
    val = open_set("calibration")
    model = net.Extent().to(device(), memory_format=torch.channels_last)
    print(len(train), len(val), device(), sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, EPOCHS * (len(train) // BATCH), eta_min=0.00012
    )
    rng = np.random.default_rng(SEED)
    best = 1e10
    history = []
    with ThreadPoolExecutor(6) as pool:
        test = list(batches(pool, val, range(512), SEED + 700000))
        for epoch in range(EPOCHS):
            model.train()
            for step, (x, y) in enumerate(
                batches(pool, train, rng.permutation(len(train)), SEED + epoch * 10000)
            ):
                opt.zero_grad(set_to_none=True)
                loss = net.loss(model(x), y)
                loss.backward()
                opt.step()
                scheduler.step()
                if step % 60 == 0:
                    print(epoch + 1, step, round(loss.item(), 4), round(time.time() - tic, 1))
            model.eval()
            with torch.no_grad():
                total = []
                for x, y in test:
                    scores = model(x)

                    def iou(z, y=y):
                        a = z > 0
                        b = y[:, 0] > 0.5
                        return ((a & b).sum((-1, -2)) / (a | b).sum((-1, -2)).clamp_min(1)).mean()

                    total.append(
                        torch.stack([net.loss(scores, y), iou(x[:, 3]), iou(scores[:, 0])])
                    )
                loss, base, out = torch.stack(total).mean(0).cpu().numpy().tolist()
            history.append(dict(epoch=epoch + 1, loss=loss, locator=base, mask=out))
            print(history[-1])
            if loss < best:
                best = loss
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, WEIGHTS)
    save(
        OUT / "fit.json",
        dict(
            history=history,
            selection="min calibration loss",
            seed=SEED,
            torch=str(torch.__version__),
            device=device(),
            files={
                str(p): digest(p)
                for p in [
                    WEIGHTS,
                    Path(__file__),
                    Path(net.__file__),
                    Path(__file__).with_name("samples_whole_eaves.py"),
                    SPLIT,
                    WORK / "train.json",
                    WORK / "calibration.json",
                ]
            },
        ),
    )


if __name__ == "__main__":
    train()
