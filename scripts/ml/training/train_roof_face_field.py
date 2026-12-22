"""Train a dense RGB-and-outline predictor for roof planes, folds and peaks."""

import argparse
import json
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .. import direct_roof_crests as old
from ..scene_training import atomic_json
from . import automatic_roof_cases as cases
from . import roof_face_labels as data
from .train_direct_valleys import ValleyNet

WORK, OUT = data.panel.WORK, data.panel.OUT


class FieldNet(ValleyNet):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(28, 40, 3, padding=1), nn.ReLU(), nn.Conv2d(40, 7, 1))


def init_model():
    card = json.loads(old.REGISTRATION.read_bytes())
    path = old.REGISTRATION.with_name(card["trainingFile"])
    if data.digest(path) != card["trainingFileSha256"]:
        raise ValueError("Changed pretrained weights")
    base = torch.load(path, map_location="cpu", weights_only=True)["state"]
    net = FieldNet()
    existing = net.state_dict()
    shared = {
        k: v
        for k, v in base.items()
        if k in existing and existing[k].shape == v.shape and not k.startswith("head.")
    }
    if set(shared) != {k for k in existing if not k.startswith("head.")}:
        raise ValueError("Unexpected image encoder")
    net.load_state_dict({**existing, **shared})
    with torch.no_grad():
        net.head[-1].bias[3:].fill_(-2.8)
    return net


class Corpus:
    def __init__(self, split):
        chips = []
        targets = []
        self.ids = []
        self.tiles = {}
        self.swiss = []
        for job in sorted(data.crests.jobs(split)):
            path = data.FOLDER / split / ("-".join(job) + ".npz")
            with np.load(path, allow_pickle=False) as f:
                images, labels = f["chips"], f["targets"]
                n = len(images)
                self.ids.extend(
                    [
                        [("Bern" if job[1] == "bern" else "Christchurch"), str(uid)]
                        for uid in f["ids"]
                    ]
                )
                self.swiss.extend([job[1] == "bern"] * n)
                chips.append(images)
                targets.append(labels)
                self.tiles[job[0]] = data.digest(path)
        self.x = np.concatenate(chips)
        self.y = np.concatenate(targets)
        self.swiss = np.array(self.swiss)
        if len(set(map(tuple, self.ids))) != len(self.ids):
            raise ValueError("Repeated physical building")

    def batch(self, ids, device, rng=None):
        x = torch.tensor(self.x[ids].transpose(0, 3, 1, 2), device=device).float() / 255
        y = torch.tensor(self.y[ids], device=device).float()
        if rng is not None:
            if rng.random() < 0.5:
                x = x.transpose(2, 3)
                y = y.transpose(2, 3)
                y = y[:, [1, 0, 2, 3, 4, 5, 6, 7, 8, 9]]
            for dim, ch in ((2, 1), (3, 0)):
                if rng.random() < 0.5:
                    x = x.flip((dim,))
                    y = y.flip((dim,))
                    y[:, ch] *= -1
            gain = torch.as_tensor(
                rng.uniform(0.77, 1.26, (len(ids), 1, 1, 1)), dtype=x.dtype, device=device
            )
            white = torch.as_tensor(
                rng.uniform(-0.055, 0.055, (len(ids), 3, 1, 1)), dtype=x.dtype, device=device
            )
            x[:, :3] = torch.clamp(
                x[:, :3] * gain + white + torch.randn_like(x[:, :3]) * 0.018, 0, 1
            )
        x[:, :3] = (x[:, :3] - 0.45) / 0.25
        return x, y


def objective(z, y):
    valid = y[:, 7:8]
    fold = y[:, 8:9]
    peaks = y[:, 9:10]
    grade = F.smooth_l1_loss(z[:, :2], y[:, :2], reduction="none", beta=0.16)
    grad = (grade * valid).sum() / (2 * valid.sum() + 1)
    h = (
        F.smooth_l1_loss(z[:, 2:3], y[:, 2:3].clamp(-2, 3), reduction="none", beta=0.20) * valid
    ).sum() / (valid.sum() + 1)
    truth = y[:, 3:7]
    mask = torch.cat([fold.expand(-1, 3, -1, -1), peaks], 1)
    logits = z[:, 3:7]
    prob = logits.sigmoid()
    # Sparse bands have independent normalization per fold class, including sparse valleys.
    pos = (truth * mask).sum((0, 2, 3))
    neg = ((1 - truth) * mask).sum((0, 2, 3))
    tp = (F.softplus(-logits) * truth * mask * (1 - prob).pow(1.25)).sum((0, 2, 3)) / (pos + 1)
    tn = (F.softplus(logits) * (1 - truth) * mask * prob.pow(1.25)).sum((0, 2, 3)) / (neg + 1)
    dice = 1 - (2 * (truth * prob * mask).sum((0, 2, 3)) + 1) / (
        (truth.square() * mask).sum((0, 2, 3)) + (prob.square() * mask).sum((0, 2, 3)) + 1
    )
    return 2.7 * grad + 0.55 * h + (tp + 2.4 * tn).mean() + 0.46 * dice.mean()


def train(epochs, steps):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.manual_seed(3207)
    rng = np.random.default_rng(3207)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    trainset, val = Corpus("train"), Corpus("validation")
    a, b = set(map(tuple, trainset.ids)), set(map(tuple, val.ids))
    historic = {(k[1], k[2]) for k in cases.baseline.drawings()}
    past = data.panel.prior
    for panel in (past, data.panel):
        historic.update(("Christchurch", uid) for uid in panel.roster()[1])
        historic.update(
            ("Bern", uid)
            for ids in cases.baseline.read(panel.SWISS_IDS)["tiles"].values()
            for uid in ids
        )
    if a & b or (a | b) & historic or set(trainset.tiles) & val.tiles.keys():
        raise ValueError("A survey or image was reused across splits")
    net = init_model().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0014, weight_decay=0.0007)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
    swiss, nz = np.flatnonzero(trainset.swiss), np.flatnonzero(~trainset.swiss)
    chosen = np.array_split(np.arange(len(val.ids)), max(1, int(np.ceil(len(val.ids) / 64))))
    best = float("inf")
    history = []
    for epoch in range(epochs):
        net.train()
        trained = []
        started = time.monotonic()
        for _ in range(steps):
            ids = np.r_[rng.choice(swiss, 24), rng.choice(nz, 8)]
            x, y = trainset.batch(ids, device, rng)
            opt.zero_grad(set_to_none=True)
            loss = objective(net(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            opt.step()
            trained.append(float(loss.detach()))
        sched.step()
        net.eval()
        with torch.no_grad():
            vals = [
                float(objective(net(x), y)) for ids in chosen for x, y in [val.batch(ids, device)]
            ]
        value = float(np.average(vals, weights=[len(x) for x in chosen]))
        history.append(
            dict(
                epoch=epoch + 1, train=round(float(np.mean(trained)), 5), validation=round(value, 5)
            )
        )
        if value < best:
            best = value
            best_epoch = epoch + 1
            torch.save(net.cpu().state_dict(), WORK / "field.pt")
            net.to(device)
        print(epoch + 1, round(value, 5), round(time.monotonic() - started, 1), flush=True)
    net = FieldNet().eval()
    net.load_state_dict(torch.load(WORK / "field.pt", weights_only=True, map_location="cpu"))
    target = WORK / "field.onnx"
    dummy = torch.zeros(1, 4, 96, 96)
    torch.onnx.export(
        net,
        (dummy,),
        target,
        opset_version=17,
        dynamo=False,
        input_names=["roof"],
        output_names=["fields"],
        dynamic_axes={"roof": {0: "batch"}, "fields": {0: "batch"}},
    )
    import onnxruntime as ort

    ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(target), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    x, _ = val.batch([0, 1], "cpu")
    with torch.no_grad():
        ref = net(x).numpy()
    if not np.allclose(session.run(None, {"roof": x.numpy()})[0], ref, atol=2e-4):
        raise ValueError("Export mismatch")
    atomic_json(
        OUT / "training.json",
        dict(
            training=trainset.ids,
            validation=val.ids,
            trainTiles=trainset.tiles,
            validationTiles=val.tiles,
            sources=data.digest(data.__file__),
            trainer=data.digest(__file__),
            weights=data.digest(target),
            pretraining=data.digest(old.REGISTRATION),
            bestEpoch=best_epoch,
            history=history,
            outputs=["slopeX", "slopeY", "relativeHeight", *data.KINDS],
        ),
    )
    print(
        "Fitted",
        len(trainset.ids),
        "validation",
        len(val.ids),
        "best epoch",
        best_epoch,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=42)
    parser.add_argument("--steps", type=int, default=72)
    args = parser.parse_args()
    train(args.epochs, args.steps)
