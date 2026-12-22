"""Train a monocular roof-slope model using roof surface surveys from development tiles only."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch import nn
from torch.nn import functional as F

from .. import aerial_roof_slopes as slope
from ..direct_valleys import roof_chip
from ..scene_training import atomic_json
from . import aerial_valley_roster as roster
from . import swiss_valley_labels as survey
from .heldout_valley_roofs import surveyed_valleys
from .prepare_parallel_folds import saved
from .prepare_roof_crests import surveyed_crests
from .train_aerial_valley_axes import Net
from .train_fold_retrace import save_arrays
from .train_valley_junctions import registered_roofs
from .valley_endpoint_cases import batches, bern_sets

WORK = roster.WORK / "slope-fit"
CARD = roster.ROOT / "slope-training.json"


def sources():
    cases = {t: bern_sets()[t] for t, group in batches("train") if group == "bern"}
    extra = json.loads(
        Path("docs/mooroolbark-residential/missing-valleys-v37/scorer-source.json").read_bytes()
    )
    cases.update(
        {t: (Path(".run/missing-valleys-v37/scorer"), spec) for t, spec in extra["tiles"].items()}
    )
    return cases


def excluded():
    ids = set(json.loads((roster.ROOT / "training.json").read_bytes())["calibrationIds"])
    ids.update(json.loads((roster.ROOT / "endpoint-training.json").read_bytes())["epochIds"])
    ids.update(r["id"] for r in saved(roster.previous.OUT / "drawings.json.gz"))
    for cfg in roster.SHEETS.values():
        ids.update(r["id"] for rows in saved(cfg.out / "footprints.json.gz").values() for r in rows)
    return ids


def tile(key):
    cv2.setNumThreads(1)
    banned = excluded()
    folder, spec = sources()[key]
    images, targets, ids, counts = [], [], [], []
    yy, xx = np.mgrid[:48, :48]
    coords = np.stack([xx, yy], axis=-1)
    for uid, image, roof, g, shift, tri in registered_roofs(folder, key, spec):
        if uid in banned:
            continue
        chip, origin, step = roof_chip(image, roof, g)
        xyz = (origin + coords * 2 * step - shift + 0.5) * g
        xyz[:, :, 1] = 1000 - xyz[:, :, 1]
        height, grades = survey.roof_heights(xyz, tri)
        valid = np.isfinite(height) & (chip[::2, ::2, 3] > 0)
        if valid.sum() < 40:
            continue
        y = np.zeros((5, 48, 48), dtype="f4")
        y[0, valid] = grades[:, :, 0][valid].clip(-1.8, 1.8)
        y[1, valid] = -grades[:, :, 1][valid].clip(-1.8, 1.8)
        y[4] = valid
        valleys = surveyed_valleys(tri)
        crests = surveyed_crests(tri)
        for ch, paths in ((2, valleys), (3, crests["ridge"] + crests["hip"])):
            for p in paths:
                a = np.array(p).copy()
                a[:, 1] = 1000 - a[:, 1]
                ends = (a / g - 0.5 + shift - origin) / (2 * step)
                d, e = np.rint(16 * ends).astype("int32")
                cv2.line(y[ch], tuple(d), tuple(e), 1, 1, cv2.LINE_8, 4)
            y[ch] = np.clip(gaussian_filter(y[ch], 0.65) * 1.7, 0, 1)
        images.append(chip.transpose(2, 0, 1))
        targets.append(y.astype("f2"))
        ids.append(uid)
        counts.append(len(valleys))
    save_arrays(
        WORK / (key + ".npz"),
        chip=np.array(images),
        targets=np.array(targets),
        ids=np.array(ids),
        marks=np.array(counts),
    )
    print(key, len(ids), sum(counts), flush=True)


class Slopes(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = Net()
        self.network.out = nn.Conv2d(32, 4, 1)
        with torch.no_grad():
            self.network.out.bias[2:].fill_(-3.5)

    def forward(self, x):
        return self.network(x)[0]


def loss(pred, y):
    mask = y[:, 4:5]
    w = mask * (1 + 1.6 * y[:, 2:4].amax(1, keepdim=True))
    direction = (F.smooth_l1_loss(pred[:, :2], y[:, :2], beta=0.14, reduction="none") * w).sum() / (
        2 * w.sum().clamp_min(1)
    )
    logit, edges = pred[:, 2:4], y[:, 2:4]
    response = logit.sigmoid()
    weights = mask * (1 + 12 * edges)
    ce = (
        F.binary_cross_entropy_with_logits(logit, edges, reduction="none") * weights
    ).sum() / weights.sum().clamp_min(1)
    dice = 1 - (2 * (response * edges * mask).sum((2, 3)) + 1) / (
        ((response.square() + edges.square()) * mask).sum((2, 3)) + 1
    )
    return 2.4 * direction + ce + 0.75 * (dice * (edges.amax((2, 3)) > 0.1)).mean()


def train():
    torch.set_num_threads(4)
    torch.manual_seed(4932)
    rng = np.random.default_rng(4932)
    keys = sorted(sources())
    # Whole geographic tiles select the epoch. Their labels do not fit the weights.
    epoch_tiles = {"2599-1197", "2612-1200"}
    packets = []
    for t in keys:
        with np.load(WORK / (t + ".npz"), allow_pickle=False) as z:
            packets.append((t, {k: z[k] for k in z}))
    ids = np.concatenate([a["ids"] for _, a in packets])
    if len(set(ids)) != len(ids) or set(ids) & excluded():
        raise ValueError("The roof slope splits overlap")
    valid = np.concatenate([np.full(len(a["ids"]), t in epoch_tiles) for t, a in packets])
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    x = torch.from_numpy(np.concatenate([a["chip"] for _, a in packets])).to(device)
    y = torch.from_numpy(np.concatenate([a["targets"] for _, a in packets])).to(device)
    marks = np.concatenate([a["marks"] for _, a in packets])
    del packets
    ix = np.flatnonzero(~valid)
    va = np.flatnonzero(valid)
    positive, negative = ix[marks[ix] > 0], ix[marks[ix] == 0]
    print(
        len(ix),
        "training roofs",
        len(va),
        "selection roofs",
        marks[ix].sum(),
        "training valleys",
        flush=True,
    )
    net = Slopes().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.004)
    epochs = 34
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
    history, best, state = [], float("inf"), None
    for epoch in range(epochs):
        net.train()
        batch = np.r_[
            rng.choice(positive, min(len(positive), 730), replace=False),
            rng.choice(negative, min(len(negative), 1000), replace=False),
        ]
        for b in np.array_split(rng.permutation(batch), int(np.ceil(len(batch) / 48))):
            z, target = x[b].float() / 255, y[b].float()
            for axis, normal in ((3, 0), (2, 1)):
                if rng.random() < 0.5:
                    # Predictions sit on even input pixels; flip around input pixel 47, not 47.5.
                    z = torch.roll(torch.flip(z, [axis]), -1, axis)
                    target = torch.flip(target, [axis])
                    target[:, normal] *= -1
            if rng.random() < 0.5:
                z = z.transpose(2, 3)
                target = target[:, [1, 0, 2, 3, 4]].transpose(2, 3)
            gain = 0.83 + 0.34 * torch.rand(len(b), 1, 1, 1, device=device)
            rgb = (
                z[:, :3] * gain + (torch.rand(len(b), 3, 1, 1, device=device) - 0.5) * 0.08
            ).clamp(0, 1)
            err = loss(net(torch.cat([rgb, z[:, 3:]], 1)), target)
            opt.zero_grad()
            err.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            val = float(
                np.mean(
                    [
                        float(loss(net(x[b].float() / 255), y[b].float()).cpu())
                        for b in np.array_split(va, int(np.ceil(len(va) / 56)))
                    ]
                )
            )
        history.append(val)
        if val < best:
            best = val
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(epoch + 1, round(val, 4), flush=True)
    net = Slopes().eval()
    net.load_state_dict(state)
    example = x[va[:1]].cpu().float() / 255
    torch.onnx.export(
        net,
        example,
        str(slope.IMAGE),
        input_names=["roof"],
        output_names=["slopes_and_seams"],
        opset_version=17,
        dynamo=False,
    )
    got = slope.weights(slope.DIGEST(slope.IMAGE)).run(None, {"roof": example.numpy()})[0]
    np.testing.assert_allclose(got, net(example).detach().numpy(), atol=3e-4, rtol=1e-4)
    atomic_json(
        CARD,
        dict(
            trainingIds=ids[ix].tolist(),
            epochIds=ids[va].tolist(),
            trainingValleys=int(marks[ix].sum()),
            epochTiles=sorted(epoch_tiles),
            areas={
                t: {
                    "pixels": spec["sha256"],
                    "triangles": slope.DIGEST(folder / (t + ".roofs.json")),
                }
                for t, (folder, spec) in sources().items()
            },
            history=history,
            epoch=int(np.argmin(history)) + 1,
            code=slope.DIGEST(__file__),
            weights=slope.DIGEST(slope.IMAGE),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["data", "weights"])
    if parser.parse_args().stage == "data":
        WORK.mkdir(exist_ok=True, parents=True)
        with ProcessPoolExecutor(5) as workers:
            list(workers.map(tile, sources()))
    else:
        train()
