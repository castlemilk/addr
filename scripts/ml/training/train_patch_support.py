"""Disjoint fit for the local corner and wing replay. No Vicmap targets in this module."""

import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from ..roof_patch_support import SCALE, RoofEvidence
from .predict_shadow_eaves import digest, image, read, write
from .train_eave_choice import development
from .train_missing_wings import REPORT as PRIOR
from .train_missing_wings import RUN as CACHE
from .train_missing_wings import validate_split

OUT = PRIOR / "support"
WORK = CACHE / "support"
SEED = 9274
N = 96


def split():
    groups = {key: read(PRIOR / (key + "-roofs.json")) for key in ("train", "validation", "repeat")}
    use = set(sorted({r["tile"] for r in groups["train"]})[::4])
    cal = validate_split(groups["validation"])
    folded = {
        "pixels": [r for r in groups["train"] if r["tile"] not in use],
        "selection": [r for r in groups["train"] if r["tile"] in use],
        "calibration": [r for r, ok in zip(groups["validation"], cal, strict=True) if ok],
        "survey": [r for r, ok in zip(groups["validation"], cal, strict=True) if not ok],
        "repeat": groups["repeat"],
    }
    for attr in ("id", "tile", "photo"):
        taken = set()
        for grp in folded.values():
            fields = {r[attr] for r in grp}
            if taken & fields:
                raise ValueError(f"Overlapping {attr}")
            taken.update(fields)
    return folded


def roof_data(group, source):
    for r in split()[group]:
        z = source[r["index"]]
        if (
            r["id"] != z["input"]["id"]
            or r["photo"] != z["input"]["image"]["sha256"]
            or r["tile"] != z["input"]["tile"]
        ):
            raise ValueError("Survey source drift")
        yield r["index"], z


def crops(pair):
    idx, s = pair
    rnd = np.random.default_rng(SEED + idx)
    r = s["input"]
    ref = s["reference"]
    im = np.asarray(image(r))
    pts = np.array(ref["levels"][0]["outline"]["coordinates"][0][:-1])
    hip = np.array(ref["folds"]["hip"])
    output = []
    for j in range(3):
        # Wide context on both sides of an eave, including the occasional roof centre.
        p = pts[rnd.integers(len(pts))]
        if j == 1 and len(hip):
            p = hip[rnd.integers(len(hip))].mean(0)
        if j == 2:
            p = p * 0.42 + pts.mean(0) * 0.58
        sc = r["metresPerPixel"] / rnd.uniform(SCALE * 0.8, SCALE * 1.35)
        a = cv2.getRotationMatrix2D(tuple(p), rnd.uniform(-180, 180), sc)
        a[:, 2] += N / 2 - p + rnd.uniform(-N * 0.31, N * 0.31, 2)

        def project(x, a=a):
            return np.round(np.asarray(x) @ a[:, :2].T + a[:, 2]).astype("i4")

        chip = cv2.warpAffine(im, a, (N, N), borderMode=cv2.BORDER_REFLECT_101)
        if rnd.random() < 0.35:
            chip = cv2.GaussianBlur(chip, (3, 3), 0.75)
        mask = cv2.fillPoly(np.zeros((N, N), np.uint8), [project(pts)], 1)
        rim = cv2.polylines(np.zeros_like(mask), [project(pts)], True, 1, 2)
        folds = np.zeros_like(mask)
        if len(hip):
            cv2.polylines(folds, list(project(hip)), False, 1, 2)
        valid = cv2.warpAffine(np.ones(im.shape[:2], np.uint8), a, (N, N), flags=cv2.INTER_NEAREST)
        output.append(np.dstack((chip, mask, rim, folds, valid)))
    return np.stack(output)


def train(epochs=4):
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    roster = split()
    print({k: len(v) for k, v in roster.items()})
    write(OUT / "split.json", {k: [r["id"] for r in v] for k, v in roster.items()})
    jobs = list(roof_data("pixels", development("train")))
    with ThreadPoolExecutor(6) as pool:
        batch = np.concatenate(list(pool.map(crops, jobs)))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    x = torch.from_numpy(batch)
    net = RoofEvidence().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10, eta_min=0.00022)
    print("crops", x.shape, device, flush=True)
    start = time.monotonic()
    losslog = []
    for epoch in range(epochs):
        ids = torch.randperm(len(x))
        net.train()
        losses = []
        for i, ix in enumerate(ids.split(64)):
            b = x[ix].to(device).permute(0, 3, 1, 2).float()
            if torch.rand(()) < 0.5:
                b = b.flip(3)
            photo = b[:, :3] / 127.5 - 1
            photo = photo * (0.8 + 0.5 * torch.rand((len(ix), 1, 1, 1), device=device)) + 0.24 * (
                torch.rand((len(ix), 3, 1, 1), device=device) - 0.5
            )
            y = b[:, 3:6]
            valid = b[:, 6:7]
            opt.zero_grad(set_to_none=True)
            pred = net(photo)
            ce = F.binary_cross_entropy_with_logits(pred, y, reduction="none") * valid
            error = (
                ce[:, 0] * (1 + y[:, 1])
                + 0.28 * ce[:, 1] * (1 + 4 * y[:, 1])
                + 0.14 * ce[:, 2] * (1 + 15 * y[:, 2])
            )
            loss = error.mean()
            loss.backward()
            opt.step()
            losses.append(loss.detach())
            if epoch == 0 and i in (2, 40, 180):
                print("batch", i, float(loss.detach()), time.monotonic() - start, flush=True)
        sched.step()
        losslog.append(float(torch.stack(losses).mean()))
        print(epoch + 1, losslog[-1], round(time.monotonic() - start, 2), flush=True)
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, WORK / "latest.pt")
    (OUT / "roof.pt").write_bytes((WORK / "latest.pt").read_bytes())
    write(
        OUT / "pixels.json",
        dict(
            seed=SEED,
            epochs=epochs,
            trainingLoss=losslog,
            device=device,
            split=digest(OUT / "split.json"),
            sha256=digest(OUT / "roof.pt"),
        ),
    )


if __name__ == "__main__":
    train()
