"""Independent appearance model on actual candidate-aligned aerial patches."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import section_colour_samples as pixels
from .predict_shadow_eaves import write
from .section_rank_data import CACHE, OUT, TESTS, digest, tables


def model():
    layers = []
    a = 3
    for b in (16, 24, 40):
        layers.extend(
            (
                nn.Conv2d(a, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )
        )
        a = b
    return nn.Sequential(
        *layers,
        nn.Flatten(),
        nn.Dropout(0.3),
        nn.Linear(40 * 4 * 4, 40),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(40, 1),
    )


def norm(x):
    c = x.float().permute(0, 3, 1, 2) / 255.0
    lum = c.mean(1)
    return torch.stack([(lum - 0.45) * 3, (c[:, 0] - c[:, 1]) * 7, (c[:, 2] - c[:, 1]) * 7], dim=1)


def train(device):
    torch.manual_seed(7012)
    rng = np.random.default_rng(7012)
    photos = []
    positive = []
    for group in ("train", "additional", "wide-train"):
        x = pixels.load(group)
        arr = list(tables(group, judge=True))
        y = np.vstack([v[3] for v in arr])
        if len(x) != len(y):
            raise ValueError("Wrong crop count")
        p, r = y.T
        ok = (p >= 0.73) & (r >= 0.45)
        hard = (p > 0.08) & (p < 0.55)
        include = ok | hard | ((p <= 0.08) & (rng.random(len(y)) < 0.08))
        photos.append(x[include])
        positive.append(ok[include])
    ck = model().to(device)
    data = torch.from_numpy(np.vstack(photos)).to(device)
    target = np.concatenate(positive)
    pos, neg = np.flatnonzero(target), np.flatnonzero(~target)
    print(device, len(pos), len(neg))
    t = torch.tensor(target.astype("f4"), device=device)
    opt = torch.optim.AdamW(ck.parameters(), lr=0.0025, weight_decay=0.015)
    for epoch in range(14):
        order = np.concatenate((rng.choice(pos, 6144), rng.choice(neg, 18432, replace=False)))
        rng.shuffle(order)
        for indices in np.split(order, 96):
            idx = torch.tensor(indices, device=device)
            x = norm(data.index_select(0, idx))
            if rng.random() < 0.5:
                x = x.flip(3)
            x = x + torch.randn((len(idx), 3, 1, 1), device=device) * 0.055
            z = ck(x).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(z, t.index_select(0, idx))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in (7, 11):
            for param in opt.param_groups:
                param["lr"] *= 0.35
        if epoch % 4 == 1:
            print(epoch, round(loss.item(), 3))
    path = OUT / "appearance.npz"
    np.savez_compressed(path, **{k: v.detach().cpu().numpy() for k, v in ck.state_dict().items()})
    write(
        OUT / "appearance.json",
        dict(
            sha=digest(path),
            code=digest(Path(__file__)),
            sampling=digest(Path(pixels.__file__)),
            positive=len(pos),
            negative=len(neg),
        ),
    )


def restore():
    with np.load(OUT / "appearance.npz") as weights:
        ck = model()
        ck.load_state_dict({k: torch.from_numpy(weights[k]) for k in weights.files})
    return ck.eval()


@torch.inference_mode()
def predict(ck, rgb, device="cpu"):
    x = torch.from_numpy(np.array(rgb, copy=True)).to(device)
    a = norm(x)
    return 0.5 * (ck(a).flatten() + ck(a.flip(3)).flatten()).cpu().numpy()


def run():
    torch.set_num_threads(3)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    train(device)
    ck = restore().to(device)
    for group in ("calibration", "wide-calibration", "local", *TESTS, "wide"):
        x = pixels.load(group)
        values = np.concatenate(
            [predict(ck, x[j : j + 512], device) for j in range(0, len(x), 512)]
        )
        if not np.isfinite(values).all():
            raise ValueError("Invalid scores")
        path = CACHE / (group + "-colour.npy")
        np.save(path, values)
        write(
            CACHE / (group + "-colour.json"),
            dict(
                model=digest(OUT / "appearance.json"),
                values=digest(path),
                pixels=digest(CACHE / (group + "-pixels.json")),
            ),
        )
        print(group, len(x))


if __name__ == "__main__":
    run()
