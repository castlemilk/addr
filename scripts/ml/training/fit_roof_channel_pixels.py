"""Train a full-branch optical verifier on separate roofs and realistic offset controls."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from .. import roof_channel_pixels as opt
from ..scene_training import atomic_json
from . import fit_roof_wing_channels as base
from .prepare_parallel_folds import saved
from .train_valley_branches import matching

OUT, WORK = base.OUT, base.WORK


def path(job):
    return WORK / "pixel-data" / f"{job[0]}-{job[1]}-{job[2]}.npz"


def packet(job):
    orig = {r["id"]: r for r in saved(base.prep.source(job))}
    records = saved(base.path(job))["rows"]
    patches = []
    labels = []
    ids = []
    for row in records:
        r = orig[row["id"]]
        g = r["g"]
        from shapely.geometry import Polygon

        roof = Polygon(r["ring"], r["holes"])
        with Image.open(
            base.prep.fit.prev.fit.dev.WORK / "training-photos" / (r["id"] + ".png")
        ) as im:
            crop = opt.Crops(im, roof, g)
        rng = np.random.default_rng(
            int(
                base.model.DIGEST(
                    base.prep.fit.prev.fit.dev.WORK / "training-photos" / (r["id"] + ".png")
                )[:8],
                16,
            )
        )
        p = []
        y = []
        ref = {k: np.asarray(q, float).reshape(-1, 2, 2) for k, q in row["ref"].items()}
        for k, index in (("valley", 1), ("ridge", 2), ("hip", 2)):
            for line in ref[k]:
                v = line[1] - line[0]
                length = np.linalg.norm(v)
                if length * g < 0.48:
                    continue
                u = v / length
                n = u[::-1] * [-1, 1]
                p.append(line)
                y.append(index)
                if index == 1:
                    for _ in range(4):
                        move = rng.uniform(-0.17, 0.17, size=(2, 1)) * n / g + rng.uniform(
                            -0.10, 0.10, size=(2, 1)
                        ) * u * min(length, 3 / g)
                        p.append(line + move)
                        y.append(1)
                if index == 1 or rng.random() < 0.37:
                    for sign in (-1, 1):
                        displaced = line + n * sign * rng.uniform(0.77, 1.65) / g
                        if not any(
                            matching(z * g, displaced[None] * g).any() for z in ref.values()
                        ):
                            p.append(displaced)
                            y.append(0)
        for q, t in zip(row["aerial"]["rows"], row["aerial"]["y"], strict=True):
            if not t[0] and not t[1] and rng.random() > 0.60:
                continue
            p.append(q["points"])
            y.append(1 if t[0] else 2 if t[1] else 0)
        if p:
            patches.append(crop.patches(p))
            labels.extend(y)
            ids.extend([r["id"]] * len(p))
    dst = path(job)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if patches:
        np.savez_compressed(
            dst, x=np.concatenate(patches), y=np.array(labels, dtype="u1"), ids=np.asarray(ids)
        )
    else:
        np.savez_compressed(
            dst,
            x=np.empty((0, 40, 28, 4), "u1"),
            y=np.array([], dtype="u1"),
            ids=np.array([], dtype="U50"),
        )


def train():
    import torch
    import torch.nn.functional as F
    from torch import nn

    torch.manual_seed(4809)
    torch.set_num_threads(4)
    jobs = [j for j in base.prep.fit.prev.fit.dev.batches() if j[0] != "calibration"]
    files = [np.load(path(j), allow_pickle=False) for j in jobs]
    x = np.concatenate([f["x"] for f in files])
    y = np.concatenate([f["y"] for f in files])
    ids = np.concatenate([f["ids"] for f in files])
    for f in files:
        f.close()
    split = json.loads((OUT / "training.json").read_bytes())
    ordered = sorted(split["trainingIds"])
    import hashlib

    val = set(
        sorted(ordered, key=lambda k: hashlib.sha256(("channel-optical" + k).encode()).digest())[
            ::7
        ]
    )
    if set(ids) & set(split["calibrationIds"]) or set(ids) - set(ordered):
        raise ValueError("Wrong optical training roofs")
    ca = np.isin(ids, list(val))
    tr = ~ca
    arr = torch.from_numpy(x.transpose(0, 3, 1, 2)).float() / 255
    target = torch.from_numpy(y.astype("int64"))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(6, 20, 5, padding=2),
                nn.GroupNorm(4, 20),
                nn.SiLU(),
                nn.Conv2d(20, 30, 3, padding=1, stride=2),
                nn.GroupNorm(5, 30),
                nn.SiLU(),
                nn.Conv2d(30, 40, 3, padding=1, stride=2),
                nn.GroupNorm(5, 40),
                nn.SiLU(),
                nn.Conv2d(40, 48, 3, padding=1),
                nn.GroupNorm(6, 48),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d((2, 1)),
            )
            self.head = nn.Sequential(
                nn.Flatten(), nn.Linear(96, 48), nn.SiLU(), nn.Dropout(0.16), nn.Linear(48, 3)
            )

        def forward(self, patch):
            gray = patch[:, :3].mean(1, keepdim=True)
            std = torch.sqrt(
                ((gray - gray.mean((2, 3), keepdim=True)) ** 2).mean((2, 3), keepdim=True) + 0.0008
            )
            features = torch.cat(
                [
                    patch,
                    (gray - gray.mean((2, 3), keepdim=True)) / std,
                    torch.abs(gray - torch.roll(gray, 1, dims=3)) / std,
                ],
                1,
            )
            return self.head(self.conv(features))

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = Net().to(dev)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0017, weight_decay=0.012)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 24, eta_min=0.00016)
    rng = np.random.default_rng(4809)
    counts = np.bincount(y[tr], minlength=3)
    lossw = torch.tensor((counts.sum() / (3 * counts)) ** 0.65, dtype=torch.float32, device=dev)
    valix = np.flatnonzero(ca)
    valscore = None
    best = None
    history = []
    for epoch in range(24):
        net.train()
        for chunk in np.array_split(
            rng.permutation(np.flatnonzero(tr)), max(1, int(tr.sum() / 160))
        ):
            batch = arr[chunk].to(dev)
            if rng.random() < 0.5:
                batch = batch.flip((2,))
            if rng.random() < 0.5:
                batch = batch.flip((3,))
            jitter = torch.rand((len(batch), 1, 1, 1), device=dev) * 0.35 + 0.82
            rgb = (
                batch[:, :3] * jitter
                + (torch.rand((len(batch), 3, 1, 1), device=dev) - 0.5) * 0.085
            ).clamp(0, 1)
            scores = net(torch.cat((rgb, batch[:, 3:]), 1))
            loss = F.cross_entropy(scores, target[chunk].to(dev), weight=lossw)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            scored = torch.cat(
                [
                    net(arr[ch].to(dev)).cpu()
                    for ch in np.array_split(valix, max(1, len(valix) // 180))
                ]
            )
            val_loss = float(F.cross_entropy(scored, target[valix], weight=lossw.cpu()))
        history.append(val_loss)
        if valscore is None or val_loss < valscore:
            valscore = val_loss
            best = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(epoch + 1, round(val_loss, 4), flush=True)
    net = net.cpu().eval()
    net.load_state_dict(best)
    # The input crop dimensions contain ten by seven activations; fixed pooling exports portably.
    net.conv[-1] = nn.AvgPool2d((5, 7), stride=(5, 7))
    torch.onnx.export(
        net,
        torch.zeros(1, 4, 40, 28),
        str(opt.IMAGE),
        input_names=["patch"],
        output_names=["roles"],
        dynamic_axes={"patch": {0: "n"}, "roles": {0: "n"}},
        opset_version=17,
        dynamo=False,
    )
    sha = base.model.DIGEST(opt.IMAGE)
    probs = opt.predict(x[:8], sha)
    with torch.no_grad():
        z = arr[:8]
        want = (
            torch.stack(
                [torch.softmax(net(v), 1) for v in (z, z.flip((2,)), z.flip((3,)), z.flip((2, 3)))]
            )
            .mean(0)
            .numpy()
        )
    np.testing.assert_allclose(probs, want, atol=3e-5)
    atomic_json(
        OUT / "pixel-training.json",
        dict(
            weight=sha,
            trainingIds=sorted(set(ids[tr])),
            validationIds=sorted(set(ids[ca])),
            classes=["background", "valley", "ridge or hip"],
            examples=[int(v) for v in counts],
            validationLoss=history,
            selectedEpoch=1 + int(np.argmin(history)),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("data", "fit"))
    if p.parse_args().stage == "data":
        jobs = [j for j in base.prep.fit.prev.fit.dev.batches() if j[0] != "calibration"]
        with ProcessPoolExecutor(5, initializer=base.prep.fit.prev.fit.roster.init) as pool:
            list(pool.map(packet, jobs))
    else:
        train()
