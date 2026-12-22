"""Learn line centres, symmetric endpoint offsets and trough responses from registered training photos."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from shapely.geometry import Polygon
from torch import nn
from torch.nn import functional as F

from .. import aerial_valley_axes as axes
from ..direct_valleys import roof_chip
from ..scene_training import atomic_json
from . import aerial_valley_roster as roster
from . import fit_roof_wing_channels as old
from . import prepare_direct_valleys as chips
from .prepare_parallel_folds import saved


def hash_id(uid):
    return hashlib.sha256(("aerial-axes-v49/" + uid).encode()).digest()


def samples():
    excluded = {str(r["id"]) for r in saved(roster.previous.OUT / "drawings.json.gz")}
    for sheet in roster.SHEETS.values():
        excluded.update(
            str(r["id"]) for rs in saved(sheet.out / "footprints.json.gz").values() for r in rs
        )
    split = json.loads((old.OUT / "training.json").read_bytes())
    excluded.update(split["calibrationIds"])
    registered_inputs = json.loads(chips.direct.REGISTRATION.read_bytes())["trainingInputHashes"][
        "train"
    ]
    rows = {}
    sources = {}
    for p in sorted((chips.WORK / "train").glob("*.npz")):
        cp = Path(".run/roof-creases-v9/train") / p.name
        sources[p.name] = [axes.DIGEST(p), axes.DIGEST(cp)]
        with np.load(p, allow_pickle=False) as v, np.load(cp, allow_pickle=False) as c:
            labels = json.loads(str(v["rows"]))
            crests = {str(r["id"]): (i, r) for i, r in enumerate(json.loads(str(c["rows"])))}
            images = v["chips"]
            paired = c["chips"]
            key, group = p.stem.rsplit("-", 1)
            if chips.input_hash(images, str(v["rows"])) != registered_inputs[f"{group}/{key}"]:
                raise ValueError("Unregistered aerial training pixels")
            for i, r in enumerate(labels):
                uid = str(r["roof"])
                if uid in excluded or uid in rows:
                    continue
                ci, other = crests[uid]
                if not np.array_equal(images[i], paired[ci]):
                    raise ValueError("Training creases are misregistered")
                rows[uid] = (
                    images[i],
                    [r["lines"], other["ridge"] + other["hip"]],
                    r["negatives"],
                    p.name.endswith("-bern.npz"),
                )
    # Add development roofs once, with complete survey references.
    for job in old.prep.fit.prev.fit.dev.batches():
        if job[0] == "calibration":
            continue
        for r in saved(old.prep.source(job)):
            uid = r["id"]
            if uid in rows or uid in excluded:
                continue
            file = old.prep.fit.prev.fit.dev.WORK / "training-photos" / (uid + ".png")
            with Image.open(file) as im:
                chip, origin, step = roof_chip(im, Polygon(r["ring"], r["holes"]), r["g"])
            paths = [
                ((np.asarray(k).reshape(-1, 2, 2) - origin) / step).tolist()
                for k in (r["ref"]["valley"], r["ref"]["ridge"] + r["ref"]["hip"])
            ]
            rows[uid] = (chip, paths, paths[1], True)
    # Negative Christchurch photos contain partial line labels. Their measured non-valley lines are the only negatives.
    pos = [k for k, r in rows.items() if r[1][0]]
    neg = sorted((k for k, r in rows.items() if not r[1][0] and (r[3] or r[2])), key=hash_id)
    ids = sorted(pos + neg[: min(len(neg), len(pos) * 2)], key=hash_id)
    epoch = {k for k in ids if hash_id(k)[4] % 11 == 0}
    if set(ids) & excluded:
        raise ValueError("A held-out roof entered the aerial fit")
    return rows, ids, epoch, sources


def targets(paths, neg, complete):
    y = np.zeros((14, 48, 48), np.float32)
    y[12:] = 1 if complete else 0
    for p in neg:
        a, b = np.rint(np.array(p) / 2).astype(int)
        cv2.line(y[12], tuple(a), tuple(b), 1, 4)
    for role, group in enumerate(paths):
        for p in sorted(group, key=lambda p: -np.linalg.norm(np.subtract(*p))):
            a, b = np.asarray(p) / 2
            mid = (a + b) / 2
            if (mid < 0).any() or (mid > 47).any() or np.linalg.norm(a - b) < 1.3:
                continue
            x, z = mid.round().astype(int)
            cv2.line(
                y[2 + role],
                tuple((a * 16).round().astype(int)),
                tuple((b * 16).round().astype(int)),
                1,
                1,
                cv2.LINE_8,
                4,
            )
            if not complete:
                cv2.line(
                    y[12 + role], tuple(a.round().astype(int)), tuple(b.round().astype(int)), 1, 6
                )
            # Several positions vote for the same continuous segment.
            for j in range(max(0, z - 2), min(48, z + 3)):
                for i in range(max(0, x - 2), min(48, x + 3)):
                    e = mid - [i, j]
                    val = np.exp(-0.5 * (e @ e) / 0.95**2)
                    if val <= y[role, j, i]:
                        continue
                    y[role, j, i] = val
                    start = 4 + 4 * role
                    y[start : start + 2, j, i] = e
                    y[start + 2 : start + 4, j, i] = (b - a) / (2 * axes.SCALE)
    for k in (2, 3):
        y[k] = np.clip(gaussian_filter(y[k], 0.65) * 1.8, 0, 1)
    return y


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.SiLU(),
        nn.Conv2d(o, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.SiLU(),
    )


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(4, 20, 5, stride=2, padding=2), nn.BatchNorm2d(20), nn.SiLU()
        )
        self.a = block(20, 24)
        self.b = block(24, 36)
        self.c = block(36, 52)
        self.d = block(52, 72)
        self.decode = block(72 + 52, 50)
        self.middle = block(50 + 36, 36)
        self.fine = block(36 + 24, 32)
        self.out = nn.Conv2d(32, 12, 1)
        self.form = nn.Sequential(nn.Linear(72 * 2, 64), nn.SiLU(), nn.Linear(64, 2))
        with torch.no_grad():
            self.out.bias[:4].fill_(-3.3)

    def forward(self, x):
        a = self.a(self.stem(x))
        b = self.b(F.max_pool2d(a, 2))
        c = self.c(F.max_pool2d(b, 2))
        d = self.d(F.max_pool2d(c, 2))

        def up(t, s):
            return torch.cat(
                (F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False), s), 1
            )

        h = self.fine(up(self.middle(up(self.decode(up(d, c)), b)), a))
        return self.out(h), self.form(torch.cat((d.mean((2, 3)), d.amax((2, 3))), 1))


def loss(res, y, form):
    pred, cl = res
    total = torch.zeros((), device=y.device)
    for role in (0, 1):
        prob = pred[:, role].sigmoid()
        heat = y[:, role]
        valid = y[:, 12 + role]
        heatloss = F.binary_cross_entropy_with_logits(pred[:, role], heat, reduction="none")
        center = (
            heatloss * (prob - heat).abs().detach().pow(1.35) * (1 + 13 * heat) * valid
        ).sum() / (valid.sum() * 0.09 + 1)
        where = (heat > 0.31).float()[:, None] * heat[:, None]
        j = 4 + 4 * role
        off = (
            F.smooth_l1_loss(pred[:, j : j + 2], y[:, j : j + 2], reduction="none") * where
        ).sum() / (2 * where.sum() + 1)
        vector = pred[:, j + 2 : j + 4]
        truth = y[:, j + 2 : j + 4]
        axis = torch.minimum(
            F.smooth_l1_loss(vector, truth, reduction="none", beta=0.16).sum(1),
            F.smooth_l1_loss(vector, -truth, reduction="none", beta=0.16).sum(1),
        )
        vectorloss = (axis * where[:, 0]).sum() / (2 * where.sum() + 1)
        line = y[:, 2 + role]
        p = pred[:, 2 + role].sigmoid()
        seg = (
            F.binary_cross_entropy_with_logits(pred[:, 2 + role], line, reduction="none")
            * (1 + 5 * line)
            * valid
        ).sum() / (valid.sum() + 1)
        dice = 1 - (2 * (p * line).sum((1, 2)) + 1) / (
            (p.square() * valid).sum((1, 2)) + line.square().sum((1, 2)) + 1
        )
        seg = seg + (dice * (line.amax((1, 2)) > 0.15)).mean()
        total += (center + 0.55 * off + 1.35 * vectorloss + 0.65 * seg) * (1 if role == 0 else 0.42)
    known = form >= 0
    return total + 0.22 * (
        F.binary_cross_entropy_with_logits(cl, form.clamp_min(0), reduction="none") * known
    ).sum() / known.sum().clamp_min(1)


def train():
    torch.manual_seed(4917)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    data, ids, validation, sources = samples()
    y = np.stack([targets(data[k][1], data[k][2], data[k][3]) for k in ids]).astype("f2")
    chip = np.stack([data[k][0].transpose(2, 0, 1) for k in ids])
    form = np.array(
        [
            [
                int(bool(data[k][1][0])) if data[k][1][0] or data[k][3] else -1,
                int(not data[k][1][0] and len(data[k][1][1]) <= 1) if data[k][3] else -1,
            ]
            for k in ids
        ],
        dtype="f4",
    )
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    X = torch.from_numpy(chip).to(dev)
    Y = torch.from_numpy(y).to(dev)
    Z = torch.from_numpy(form).to(dev)
    train = np.flatnonzero([k not in validation for k in ids])
    va = np.flatnonzero([k in validation for k in ids])
    rng = np.random.default_rng(4917)
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.004)
    epochs = 28
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00015)
    samples_pos = train[form[train, 0] > 0]
    samples_neg = train[form[train, 0] <= 0]
    best = np.inf
    bestparams = None
    history = []
    print(
        "Eligible selected roofs",
        len(ids),
        "fit",
        len(train),
        "epoch selection",
        len(va),
        "labelled valleys",
        sum(len(data[k][1][0]) for k in ids if k not in validation),
        flush=True,
    )
    for epoch in range(epochs):
        net.train()
        ix = np.r_[
            rng.choice(samples_pos, min(760, len(samples_pos)), replace=False),
            rng.choice(samples_neg, min(1050, len(samples_neg)), replace=False),
        ]
        for group in np.array_split(rng.permutation(ix), int(np.ceil(len(ix) / 48))):
            x = X[group].float() / 255
            y = Y[group].float()
            z = Z[group]
            # All terms transform together, including offsets and undirected half-vectors.
            if rng.random() < 0.5:
                x = x.flip((3,))
                y = y.flip((3,))
                y[:, [4, 6, 8, 10]] *= -1
                y[:, [4, 8]] += 0.5
            if rng.random() < 0.5:
                x = x.flip((2,))
                y = y.flip((2,))
                y[:, [5, 7, 9, 11]] *= -1
                y[:, [5, 9]] += 0.5
            if rng.random() < 0.5:
                x = x.transpose(2, 3)
                y = y.transpose(2, 3)
                y = y[:, [0, 1, 2, 3, 5, 4, 7, 6, 9, 8, 11, 10, 12, 13]]
            gain = 0.75 + torch.rand((len(group), 1, 1, 1), device=dev) * 0.50
            rgb = (
                x[:, :3] * gain + (torch.rand((len(group), 3, 1, 1), device=dev) - 0.5) * 0.10
            ).clamp(0, 1)
            optimloss = loss(net(torch.cat((rgb, x[:, 3:]), 1)), y, z)
            opt.zero_grad()
            optimloss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.5)
            opt.step()
        sch.step()
        net.eval()
        with torch.no_grad():
            val = np.mean(
                [
                    float(loss(net(X[j].float() / 255), Y[j].float(), Z[j]).cpu())
                    for j in np.array_split(va, int(np.ceil(len(va) / 56)))
                ]
            )
        history.append(float(val))
        if val < best:
            best = val
            bestparams = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(epoch + 1, round(val, 4), flush=True)
    net = Net().cpu().eval()
    net.load_state_dict(bestparams)
    torch.onnx.export(
        net,
        torch.zeros(1, 4, 96, 96),
        str(axes.IMAGE),
        input_names=["roof"],
        output_names=["axes", "form"],
        opset_version=17,
        dynamo=False,
    )
    image = torch.from_numpy(chip[0:1]).float() / 255
    with torch.no_grad():
        expected = net(image)
    got = axes.session(axes.DIGEST(axes.IMAGE)).run(None, {"roof": image.numpy()})
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_allclose(a, b.numpy(), atol=3e-4, rtol=1e-4)
    manifest = dict(
        trainingIds=[ids[i] for i in train],
        epochIds=[ids[i] for i in va],
        trainingValleys=sum(len(data[ids[i]][1][0]) for i in train),
        epoch=int(np.argmin(history)) + 1,
        validationLoss=history,
        archives=sources,
        sha256=axes.DIGEST(axes.IMAGE),
        code=axes.DIGEST(__file__),
    )
    atomic_json(roster.ROOT / "endpoint-training.json", manifest)


if __name__ == "__main__":
    train()
