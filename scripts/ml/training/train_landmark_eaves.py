"""Fit a reliability map using straight native edge samples, plus real development-only uncertainties."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from shapely import Polygon

from .. import eave_pairs as e
from .. import landmark_eaves as model
from . import train_eave_pairs as prev
from .annotate_landmark_eaves import MARKS
from .capture_landmark_eaves import LOCK, OUT, WORK, digest, read, verify
from .train_eave_observer import WEIGHT, seal

DIR = Path("data/training/roof-surfaces/20261217-landmark-eaves")
WEIGHT_FILE = DIR / "fusion.pt"
FIT = OUT / "fit.json"
SEED = 721014


def features(rgb, sha, stats):
    f = WORK / "features" / (sha + ".npz")
    if not f.exists():
        return prev.prior.latent(rgb, sha, stats)
    with np.load(f) as d:
        if str(d["source"]) != sha or str(d["encoder"]) != WEIGHT:
            raise ValueError("Unbound source")
        return prev.prior.side.fit.m.project(d, stats)


def network():
    return model.Fusion(prev.load("colour"), prev.load("joint"))


def reload():
    if digest(WEIGHT_FILE) != read(FIT)["sha"]:
        raise ValueError("Weights")
    net = network()
    net.head.load_state_dict(torch.load(WEIGHT_FILE, weights_only=True, map_location="cpu"))
    return net.eval()


def inputs():
    a, b = prev.inputs()
    t, w, ids, photos = a
    batch = [t]
    length = [w]
    stats = prev.prior.side.fit.load_stats()
    for row in read(MARKS)["rows"]:
        take = row["used"]
        if not take:
            continue
        r = row["sha"]
        if row["role"] != "train" or digest(row["photo"]) != r or r in b[3]:
            raise ValueError("Invalid split")
        with Image.open(row["photo"]) as photo:
            img = np.array(photo.convert("RGB"))
        bank, g = e.strips(
            img, features(img, r, stats), Polygon(row["points"]), row["g"], 2 * e.R + e.PAD + 1
        )
        batch.append(torch.tensor(bank[take]))
        length.append(torch.tensor(g[take], dtype=t.dtype))
        ids.extend([row["id"] + "/" + str(i) for i in take])
        photos.append(r)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate edge")
    return torch.cat(batch), torch.cat(length), ids, photos, b


def main():
    verify()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED + 1)
    DIR.mkdir(exist_ok=True)
    base, length, ids, photos, cal = inputs()
    dev = prev.validation(cal)
    print("fit", len(ids), len(set(photos)), len(cal[0]))
    net = network()
    opt = torch.optim.AdamW(net.head.parameters(), lr=0.003, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 18, eta_min=0.0002)
    history = []
    best = None
    for j in range(18):
        losses = []
        for ix in torch.randperm(len(base), generator=rng).split(56):
            y = prev.targets(length[ix], rng)
            y[::6] = 0
            x = e.disturb(base[ix], y)
            flip = torch.rand(len(x), generator=rng) < 0.5
            x[flip] = x[flip].flip(2)
            y[flip] = y[flip].flip(1)
            # Interrupt a minority of stations. The other end must continue to support the same line.
            for u in range(0, len(x), 5):
                h = int(torch.randint(0, 10, (), generator=rng))
                x[u, :9, h : h + 2] = 0
            opt.zero_grad(set_to_none=True)
            loss = e.bank_loss(net(x), y).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.head.parameters(), 3.0)
            opt.step()
            losses.append(loss.item())
        scheduler.step()
        check = prev.assess(net, dev)
        key = (
            sum(s["parallel"]["miss"] + s["pair"]["miss"] for s in check.values()),
            sum(s["pair"]["mae"] for s in check.values()),
        )
        history.append(dict(epoch=j + 1, loss=float(np.mean(losses)), check=check))
        if best is None or key < best:
            best = key
            chosen = j
            state = {k: t.detach().clone() for k, t in net.head.state_dict().items()}
        print(j + 1, key)
    if not WEIGHT_FILE.exists():
        with WEIGHT_FILE.open("xb") as f:
            torch.save(state, f)
    paths = [LOCK, MARKS, prev.FIT, Path(model.__file__), Path(__file__), OUT / "plan.md"]
    seal(
        FIT,
        dict(
            seed=SEED,
            sha=digest(WEIGHT_FILE),
            ids=ids,
            photos=sorted(set(photos)),
            validation=cal[2],
            chosen=chosen + 1,
            epochs=history,
            files={str(p): digest(p) for p in paths},
        ),
    )
    if prev.assess(reload(), dev) != history[chosen]["check"]:
        raise ValueError("Different checkpoint")
    print("Selected", chosen + 1)


if __name__ == "__main__":
    main()
