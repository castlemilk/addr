"""Fit on disjoint development roofs. Select entirely on the 11 calibration roofs."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from shapely import Polygon

from .. import eave_pairs as model
from . import infer_roof_decoder as infer
from . import report_roof_atlas as roster
from . import train_eave_observer as prior
from .capture_eave_pairs import BASE, OUT, digest, verify

MODELS = Path("data/training/roof-surfaces/20261217-eave-pairs")
FIT = OUT / "fit.json"
SEED = 44109
TAGS = ("joint", "colour")
seal = prior.seal


def inputs():
    stats = prior.side.fit.load_stats()
    prior.sources()
    prior.side.fit.splits()
    examples = roster.training_set()
    batches = []
    for r in examples:
        path = BASE.parent / r["photo"]
        key = digest(path)
        p = Polygon(r["xy"])
        batches.append((r["key"], p, path, key, r["used"]))
    gsd = {r["sha"]: r["g"] for r in prior.sources().values()}
    training = assemble(batches, stats, gsd)
    tests = []
    for k, t, img, p, g, sha, _ in infer.development("calibration"):
        if t != "intact":
            continue
        use = np.flatnonzero(model.spans(p)[3] * g >= 1.0).tolist()
        tests.append((k, p, img, sha, use))
    if {x[3] for x in batches} & {x[3] for x in tests} or len(tests) != 11:
        raise ValueError("Split")
    cal = assemble(tests, stats, gsd)
    if (len(training[0]), len(cal[0])) != (869, 115):
        raise ValueError("Wrong examples")
    return training, cal


def assemble(items, stats, gsd):
    bank = []
    length = []
    ids = []
    keys = []
    cache = {}
    for k, p, src, sha, use in items:
        if sha not in cache:
            if isinstance(src, Path):
                with Image.open(src) as im:
                    img = np.array(im.convert("RGB"))
            else:
                img = src
            cache[sha] = (img, prior.latent(img, sha, stats))
        rgb, features = cache[sha]
        a, s = model.strips(rgb, features, p, gsd[sha], model.R * 2 + model.PAD + 1)
        bank.append(a[use])
        length.extend(s[use])
        ids.extend(k + "/" + str(i) for i in use)
        keys.append(sha)
    return torch.tensor(np.concatenate(bank)), torch.tensor(length, dtype=torch.float32), ids, keys


def targets(length, rng, parallel=False):
    # Mix genuine parallel offsets, opposing endpoint errors, and already correct controls.
    n = len(length)

    def uniform():
        return torch.rand(n, generator=rng) * 2 - 1

    tilt = uniform() * (length * 2.4).clamp_max(22.0)
    if parallel:
        tilt *= 0
    else:
        tilt[::3] = 0
    centre = uniform() * (21 - tilt.abs() / 2)
    return torch.stack([centre - tilt / 2, centre + tilt / 2], 1)


def validation(data):
    batch, length, _, _ = data
    rng = torch.Generator().manual_seed(SEED + 33)
    return {
        k: (model.disturb(batch, v), v)
        for k, v in [
            ("intact", torch.zeros(len(batch), 2)),
            ("parallel", targets(length, rng, True)),
            ("angled", targets(length, rng)),
        ]
    }


@torch.no_grad()
def assess(net, samples):
    stats = {}
    for tag, (x, y) in samples.items():
        out = torch.cat([net(part) for part in x.split(50)])
        pair = model.offsets(out).float()
        single = (out.diagonal(dim1=-2, dim2=-1).argmax(1) - model.R)[:, None]

        def score(ends, y=y):
            d = (ends - y).abs() * model.STEP
            return dict(
                mae=float(d.mean()),
                miss=int((d.max(1).values > 0.35).sum()),
                both=int((d > 0.35).all(1).sum()),
                endErrors=int((d > 0.35).sum()),
            )

        stats[tag] = dict(
            pair=score(pair), parallel=score(single), loss=model.bank_loss(out, y).mean().item()
        )
    return stats


def load(tag):
    m = model.PairNet(tag == "joint")
    m.load_state_dict(torch.load(MODELS / (tag + ".pt"), weights_only=True, map_location="cpu"))
    return m.eval()


def train(tag, data, dev):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED + 4)
    net = model.PairNet(tag == "joint")
    base, length, _, _ = data
    base = base[:, : net.channels].contiguous()
    optim = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, 24, eta_min=0.00014)
    rows = []
    best = None
    for epoch in range(24):
        net.train()
        losses = []
        for idx in torch.randperm(len(base), generator=rng).split(48):
            y = targets(length[idx], rng)
            x = model.disturb(base[idx], y)
            flip = torch.rand(len(x), generator=rng) > 0.5
            x[flip] = x[flip].flip(2)
            y[flip] = y[flip].flip(1)
            x += 0.018 * torch.randn(x.shape, generator=rng)
            loss = model.bank_loss(net(x), y).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            optim.step()
            losses.append(loss.item())
        scheduler.step()
        v = assess(net.eval(), dev)
        key = (
            sum(r["pair"]["miss"] for r in v.values()),
            sum(r["pair"]["mae"] for r in v.values()),
        )
        rows.append(dict(passNumber=epoch + 1, train=float(np.mean(losses)), check=v))
        if best is None or key < best:
            best = key
            chosen = epoch + 1
            state = {k: a.clone() for k, a in net.state_dict().items()}
        print(tag, epoch + 1, key, round(np.mean(losses), 3))
    f = MODELS / (tag + ".pt")
    if not f.exists():
        with f.open("xb") as out:
            torch.save(state, out)
    if assess(load(tag), dev) != rows[chosen - 1]["check"]:
        raise ValueError("Reload mismatch")
    return dict(
        chosen=chosen,
        epochs=rows,
        sha=digest(f),
        parameters=sum(p.numel() for p in net.parameters()),
    )


def main():
    verify()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    MODELS.mkdir(exist_ok=True)
    data, cal = inputs()
    dev = validation(cal)
    print("training", len(data[0]), len(cal[0]))
    results = {k: train(k, data, dev) for k in TAGS}
    paths = [
        Path(model.__file__),
        Path(__file__),
        BASE,
        OUT / "plan.md",
        Path(roster.__file__),
        Path(prior.__file__),
    ]
    seal(
        FIT,
        dict(
            seed=SEED,
            train=data[2],
            calibration=cal[2],
            trainPhotos=data[3],
            calPhotos=cal[3],
            arms=results,
            files={str(f): digest(f) for f in paths},
        ),
    )


if __name__ == "__main__":
    main()
