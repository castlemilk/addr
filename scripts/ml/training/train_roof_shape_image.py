"""Learn aerial ridge, hip and valley maps and global form on distinct development roofs."""

import hashlib

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt
from shapely.geometry import Polygon
from torch import nn
from torch.nn import functional as F

from ..direct_valleys import roof_chip
from ..roof_fold_evidence import KINDS
from ..scene_training import atomic_json
from . import fit_roof_fold_refinement as prior
from .prepare_parallel_folds import saved
from .roof_shape_roster import OUT


def assignment(uid):
    key = (
        int.from_bytes(hashlib.sha256(("shape-image-47/" + uid).encode()).digest()[:4], "big") % 10
    )
    return "image" if key < 6 else "epoch" if key == 6 else "ranking"


def labels(ref, origin, step):
    maps = []
    for role in KINDS:
        canvas = np.zeros((96, 96), np.uint8)
        for path in np.array(ref[role]).reshape(-1, 2, 2):
            a, b = np.round((path - origin) * 16 / step).astype("i4")
            cv2.line(canvas, tuple(a), tuple(b), 255, 1, cv2.LINE_AA, 4)
        if canvas.any():
            d = distance_transform_edt(canvas < 48)
            maps.append(np.exp(-0.5 * (d / 1.40) ** 2))
        else:
            maps.append(np.zeros_like(canvas))
    counts = np.array([len(ref[k]) for k in KINDS])
    form = np.r_[counts > 0, np.array_equal(counts, [1, 0, 0]), counts.sum() == 0]
    return np.asarray(maps, dtype="f4"), form.astype("f4")


def samples():
    groups = {"image": [], "epoch": []}
    for job in prior.prev.fit.dev.batches():
        a, t, i, _ = job
        if a == "calibration":
            continue
        for r in saved(prior.WORK / "development" / f"{a}-{t}-{i}.json.gz"):
            part = assignment(r["id"])
            if part == "ranking" or "aerial" not in r:
                continue
            imfile = prior.prev.fit.dev.WORK / "training-photos" / (r["id"] + ".png")
            with Image.open(imfile) as image:
                chip, origin, step = roof_chip(image, Polygon(r["ring"], r["holes"]), r["g"])
            maps, form = labels(r["ref"], origin, step)
            groups[part].append((r["id"], chip.transpose(2, 0, 1), maps, form))
    return groups


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.SiLU(),
        nn.Conv2d(o, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.SiLU(),
    )


class ImageFolds(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c, self.d = block(4, 16), block(16, 24), block(24, 40), block(40, 60)
        self.e, self.f, self.h = block(100, 40), block(64, 24), block(40, 16)
        self.map = nn.Conv2d(16, 3, 1)
        self.family = nn.Linear(60, 5)

    def forward(self, x):
        a = self.a(x)
        b = self.b(F.max_pool2d(a, 2))
        c = self.c(F.max_pool2d(b, 2))
        d = self.d(F.max_pool2d(c, 2))

        def join(v, skip):
            return torch.cat(
                (F.interpolate(v, scale_factor=2, mode="bilinear", align_corners=False), skip), 1
            )

        v = self.e(join(d, c))
        v = self.f(join(v, b))
        return self.map(self.h(join(v, a))), self.family(d.mean((2, 3)))


def objective(result, y, form):
    logits, cls = result
    prob = logits.sigmoid()
    focal = (prob - y).abs().detach()
    loss = (
        F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        * (1 + 4 * y)
        * (0.3 + focal)
    ).mean()
    score = (2 * (prob * y).sum((2, 3)) + 1) / ((prob**2 + y**2).sum((2, 3)) + 1)
    present = y.amax((2, 3)) > 0.2
    dice = ((1 - score) * present).sum() / present.sum().clamp_min(1)
    return loss + 0.52 * dice + 0.09 * F.binary_cross_entropy_with_logits(cls, form)


def train():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(4739)
    torch.set_num_threads(3)
    groups = samples()
    sets = {
        k: tuple(
            torch.as_tensor(np.stack([r[i] for r in rows]), device=device).float()
            for i in (1, 2, 3)
        )
        for k, rows in groups.items()
    }
    net = ImageFolds().to(device)
    optim = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=40, eta_min=0.00018)
    rng = np.random.default_rng(4739)
    best = 10
    best_state = None
    best_epoch = None
    for epoch in range(40):
        net.train()
        data, targets, forms = sets["image"]
        for batch in np.array_split(rng.permutation(len(data)), int(np.ceil(len(data) / 24))):
            x, y = data[batch] / 255, targets[batch]
            if rng.random() < 0.5:
                x, y = x.transpose(2, 3), y.transpose(2, 3)
            for axis in (2, 3):
                if rng.random() < 0.5:
                    x, y = x.flip([axis]), y.flip([axis])
            noise = torch.randn((len(x), 3, 1, 1), device=device) * 0.065
            x = torch.cat(((x[:, :3] * (1 + noise) + noise * 0.25).clamp(0, 1), x[:, 3:]), 1)
            optim.zero_grad(set_to_none=True)
            objective(net(x), y, forms[batch]).backward()
            optim.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            data, targets, forms = sets["epoch"]
            loss = sum(
                float(
                    objective(
                        net(data[j : j + 20] / 255), targets[j : j + 20], forms[j : j + 20]
                    ).cpu()
                )
                * len(data[j : j + 20])
                for j in range(0, len(data), 20)
            ) / len(data)
        if loss < best:
            best, best_epoch = loss, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if (epoch + 1) % 5 == 0:
            print(epoch + 1, round(loss, 4), round(best, 4), flush=True)
    net.cpu().load_state_dict(best_state)
    net.eval()
    import onnxruntime as ort

    from .. import roof_shape_model

    target = roof_shape_model.CARD.with_suffix(".onnx")
    example = sets["epoch"][0][:1].cpu() / 255
    torch.onnx.export(
        net,
        (example,),
        str(target),
        input_names=["roof"],
        output_names=["folds", "form"],
        opset_version=17,
        dynamo=False,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(target), sess_options=options, providers=["CPUExecutionProvider"]
    )
    got = session.run(None, {"roof": example.numpy()})
    with torch.no_grad():
        for a, b in zip(got, net(example), strict=True):
            np.testing.assert_allclose(a, b.numpy(), atol=1.5e-4)
    atomic_json(
        OUT / "image-training.json",
        dict(
            imageIds=sorted(r[0] for r in groups["image"]),
            epochSelectionIds=sorted(r[0] for r in groups["epoch"]),
            epochs=40,
            selectedEpoch=best_epoch,
            loss=best,
            onnx=roof_shape_model.DIGEST(target),
        ),
    )
    print("Exported", best_epoch, best, flush=True)


if __name__ == "__main__":
    train()
