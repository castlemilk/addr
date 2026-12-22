"""Fit a daylight-conditioned valley or crest decision on separate surveyed roofs."""

import argparse
import gzip
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from shapely.geometry import Point
from torch import nn
from torch.nn import functional as F

from .. import native_valley_patches as patches
from ..scene_training import atomic_json
from . import native_valley_roster as roster
from . import train_aerial_roof_slopes as normals
from .heldout_valley_roofs import surveyed_valleys
from .prepare_parallel_folds import saved
from .prepare_roof_crests import surveyed_crests
from .train_fold_retrace import save_arrays
from .train_valley_junctions import registered_roofs

WORK, OUT = roster.WORK, roster.OUT


def banned():
    ids = normals.excluded() | {r["id"] for r in saved(roster.earlier.ROOT / "drawings.json.gz")}
    ids.update(r["id"] for rs in saved(OUT / "footprints.json.gz").values() for r in rs)
    return ids


def tile(key):
    cv2.setNumThreads(1)
    loc, spec = normals.sources()[key]
    exclude = banned()
    xx = []
    cc = []
    yy = []
    ids = []
    rids = []
    for uid, im, roof, g, shift, tri in registered_roofs(loc, key, spec):
        if uid in exclude:
            continue
        true = surveyed_valleys(tri)
        crests = surveyed_crests(tri)
        seed = int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        if not true and rng.random() > 0.56:
            continue
        reader = patches.Reader(im, roof, g)
        paths = []
        labels = []
        for kind, lines in ((1, true), (2, crests["hip"] + crests["ridge"])):
            for j in rng.permutation(len(lines))[: 12 if kind == 1 else 6]:
                p = np.asarray(lines[j], float).copy()
                p[:, 1] = 1000 - p[:, 1]
                p = p / g - 0.5 + shift
                d = p[1] - p[0]
                size = np.linalg.norm(d)
                if size * g < 1.3:
                    continue
                u = d / size
                n = u[::-1] * [-1, 1]
                for _ in range(4 if kind == 1 else 2):
                    h = (
                        p
                        + rng.uniform(-0.22, 0.22, (2, 1)) * n / g
                        + rng.uniform(-0.16, 0.16, (2, 1)) * d
                    )
                    paths.append(h)
                    labels.append(kind)
                for offset in rng.choice(
                    (-1.45, -0.88, 0.88, 1.45), min(2, 1 + (kind == 1)), replace=False
                ):
                    h = p + n * offset / g
                    if roof.contains(Point(h.mean(0))):
                        paths.append(h)
                        labels.append(0)
        rgb = cv2.cvtColor(reader.crop.rgb, cv2.COLOR_RGB2GRAY)
        seg = cv2.createLineSegmentDetector().detect(rgb)[0]
        if seg is not None:
            seg = np.asarray(seg).reshape(-1, 2, 2)
            truth = np.array(paths)[np.array(labels) > 0] if paths else np.empty((0, 2, 2))
            for z in rng.permutation(len(seg))[:18]:
                p = seg[z] + reader.crop.origin
                if np.linalg.norm(p[1] - p[0]) * g < 1.2 or not roof.contains(Point(p.mean(0))):
                    continue
                from .train_valley_branches import matching

                if len(truth) and matching(truth * g, p[None] * g).any():
                    continue
                paths.append(p)
                labels.append(0)
        if not paths:
            continue
        x, c = reader.inputs(paths)
        xx.extend(x)
        cc.extend(c)
        yy.extend(labels)
        rids.extend([len(ids)] * len(x))
        ids.append(uid)
    save_arrays(
        WORK / (key + ".npz"),
        x=np.asarray(xx),
        context=np.asarray(cc),
        labels=np.asarray(yy),
        ids=np.asarray(ids),
        index=np.asarray(rids),
    )
    print(key, len(ids), np.bincount(yy, minlength=3).tolist(), flush=True)


class PatchNet(nn.Module):
    def __init__(self):
        super().__init__()
        mods = []
        i = 6
        for o in (24, 36, 48, 64):
            mods.extend(
                [
                    nn.Conv2d(i, o, 3, padding=1, bias=False),
                    nn.BatchNorm2d(o),
                    nn.SiLU(),
                    nn.Conv2d(o, o, 3, padding=1, bias=False),
                    nn.BatchNorm2d(o),
                    nn.SiLU(),
                    nn.MaxPool2d(2),
                ]
            )
            i = o
        self.image = nn.Sequential(*mods)
        self.read = nn.Sequential(
            nn.Linear(128 + 12, 80), nn.SiLU(), nn.Dropout(0.15), nn.Linear(80, 3)
        )

    def forward(self, image, light):
        a = self.image(image).flatten(1)
        return self.read(torch.cat([a, light], 1))


def train():
    torch.manual_seed(4951)
    torch.set_num_threads(4)
    rng = np.random.default_rng(4951)
    packets = []
    for k in sorted(normals.sources()):
        with np.load(WORK / (k + ".npz"), allow_pickle=False) as z:
            packets.append((k, {n: z[n] for n in z}))
    epoch = {"2599-1197", "2612-1200"}
    train_ids = [uid for k, z in packets if k not in epoch for uid in z["ids"].tolist()]
    val_ids = [uid for k, z in packets if k in epoch for uid in z["ids"].tolist()]
    if (
        len(set(train_ids + val_ids)) != len(train_ids) + len(val_ids)
        or set(train_ids + val_ids) & banned()
    ):
        raise ValueError("Native roof patch leakage")
    va = np.concatenate([np.full(len(z["labels"]), k in epoch) for k, z in packets])
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    y = np.concatenate([z["labels"] for _, z in packets])
    x = torch.from_numpy(np.concatenate([z["x"] for _, z in packets])).to(dev)
    c = torch.from_numpy(np.concatenate([z["context"] for _, z in packets])).to(dev)
    labels = torch.from_numpy(y).long().to(dev)
    del packets
    net = PatchNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.004)
    epochs = 23
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
    groups = [np.flatnonzero((y == i) & ~va) for i in range(3)]
    test = np.concatenate(
        [
            rng.choice(
                np.flatnonzero((y == i) & va), min(1300, ((y == i) & va).sum()), replace=False
            )
            for i in range(3)
        ]
    )
    print("Train", len(train_ids), [len(b) for b in groups], "selection", len(val_ids), flush=True)
    best = np.inf
    state = None
    history = []
    for e in range(epochs):
        ix = rng.permutation(
            np.concatenate([rng.choice(z, min(3400, len(z)), replace=False) for z in groups])
        )
        net.train()
        for b in np.array_split(ix, int(np.ceil(len(ix) / 160))):
            image = x[b].float() / 255
            gain = torch.rand(len(b), 1, 1, 1, device=dev) * 0.28 + 0.86
            image[:, :3] = (image[:, :3] * gain).clamp(0, 1)
            col = net(image, c[b])
            err = F.cross_entropy(col, labels[b], label_smoothing=0.045)
            opt.zero_grad()
            err.backward()
            opt.step()
        sch.step()
        net.eval()
        with torch.no_grad():
            logits = torch.cat(
                [
                    net(x[b].float() / 255, c[b])
                    for b in np.array_split(test, int(np.ceil(len(test) / 192)))
                ]
            )
            value = float(F.cross_entropy(logits, labels[test]).cpu())
        history.append(value)
        if value < best:
            best = value
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(e + 1, round(value, 4), flush=True)
    net = PatchNet().eval()
    net.load_state_dict(state)
    example = (x[test[:3]].cpu().float() / 255, c[test[:3]].cpu())
    torch.onnx.export(
        net,
        example,
        str(patches.IMAGE),
        input_names=["image", "light"],
        output_names=["roles"],
        dynamic_axes={"image": {0: "lines"}, "light": {0: "lines"}, "roles": {0: "lines"}},
        opset_version=17,
        dynamo=False,
    )
    actual = patches.session(patches.DIGEST(patches.IMAGE)).run(
        None, dict(zip(("image", "light"), [v.numpy() for v in example], strict=True))
    )[0]
    np.testing.assert_allclose(actual, net(*example).detach().numpy(), atol=3e-4, rtol=1e-4)
    (OUT / "photo-training-source.py.gz").write_bytes(
        gzip.compress(Path(__file__).read_bytes(), mtime=0)
    )
    atomic_json(
        OUT / "training.json",
        dict(
            trainingIds=train_ids,
            epochIds=val_ids,
            counts=[len(z) for z in groups],
            history=history,
            epoch=int(np.argmin(history)) + 1,
            code=patches.DIGEST(__file__),
            input=patches.DIGEST(patches.__file__),
            weights=patches.DIGEST(patches.IMAGE),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("data", "weights"))
    if p.parse_args().stage == "data":
        with ProcessPoolExecutor(5) as w:
            list(w.map(tile, normals.sources()))
    else:
        train()
