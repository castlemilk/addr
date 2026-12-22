"""Fit an orientation-specific valley instance head and roof slope from registered survey roofs."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .. import missing_valley_field as field
from .. import valley_edge_coverage as parent
from ..scene_training import atomic_json
from . import missing_valley_roster as roster
from . import roof_face_labels as labels
from . import valley_edge_data as development
from .prepare_parallel_folds import compressed, saved
from .train_direct_valleys import ValleyNet

MODEL = parent.CARD.with_name("missing-valley-field-v37.onnx")
WORK = roster.WORK / "chips"


def jobs():
    return [("original", t) for split, t in development.jobs() if split == "train"] + [
        ("detector", t) for t in roster.DEVELOPMENT["detector"][1]
    ]


def paths(area, t):
    return WORK / (area + "-" + t + ".npz"), WORK / (area + "-" + t + ".json.gz")


def prepare(job):
    cv2.setNumThreads(1)
    area, t = job
    if area == "original":
        folder, spec = labels.crests.bern_sets()[t]
        ids = development.splits()["train"]
    else:
        folder, manifest, shapes = roster.files(area)
        spec = roster.old.earlier.read(manifest)["tiles"][t]
        ids = {r["id"] for r in saved(shapes)[t]}
    pictures = []
    slopes = []
    rows = []
    for uid, im, roof, g, shift, tri in labels.crests.registered_roofs(folder, t, spec):
        if uid not in ids:
            continue
        true = np.asarray(labels.swiss_lines(tri, g, shift)["valley"]).reshape(-1, 2, 2)
        for chip, origin, step in field.windows(im, roof, g):
            pts = (true - origin) / step
            inside = ((pts.max(1) > -2) & (pts.min(1) < field.SIDE + 2)).all(1)
            height, grade = labels.measured_surface(origin, step, field.GRID, g, shift, tri)
            slope = np.nan_to_num(grade).clip(-1.5, 1.5)
            valid = np.isfinite(height) & np.isfinite(grade).all(2) & (chip[1::2, 1::2, 3] > 0)
            rows.append(dict(roof=uid, tile=t, area=area, valleys=pts[inside].tolist()))
            pictures.append(chip)
            slopes.append(np.concatenate([slope, valid[..., None]], 2).astype(np.float16))
    a, b = paths(*job)
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a, photos=np.asarray(pictures), grade=np.asarray(slopes))
    compressed(b, rows)
    print("Prepared", job, len({r["roof"] for r in rows}), len(rows), flush=True)


def target(lines):
    n = field.GRID
    out = np.zeros((field.BINS, 6, n, n), np.float32)
    for line in lines:
        p = (np.asarray(line) - 0.5) / 2
        v = p[1] - p[0]
        length = np.linalg.norm(v)
        if length < 1.4:
            continue
        mid = p.mean(0)
        k = int(np.rint(np.arctan2(v[1], v[0]) / field.ANGLE)) % field.BINS
        u = v / length
        if u @ field.AXES[k] < 0:
            u = -u
        angle = np.arctan2(u @ field.NORMALS[k], u @ field.AXES[k]) / field.ANGLE
        starts = np.maximum(0, np.floor(p.min(0) - 4).astype(int))
        stops = np.minimum(n, np.ceil(p.max(0) + 5).astype(int))
        x0, y0 = starts
        x1, y1 = stops
        if x1 <= x0 or y1 <= y0:
            continue
        y, x = np.mgrid[y0:y1, x0:x1]
        offsets = np.stack([x - mid[0], y - mid[1]], -1)
        along = (offsets @ u).clip(-length / 2, length / 2)
        d2 = ((offsets - along[..., None] * u) ** 2).sum(-1)
        seam = np.exp(-d2 / (2 * 0.72**2))
        center = np.exp(-(offsets**2).sum(-1) / (2 * 0.83**2))
        layer = out[k, :, y0:y1, x0:x1]
        closer = seam > layer[1]
        layer[0] = np.maximum(layer[0], center)
        layer[1] = np.maximum(layer[1], seam)
        layer[2, closer] = -(offsets[closer] @ field.AXES[k]) / 7
        layer[3, closer] = -(offsets[closer] @ field.NORMALS[k]) / 7
        layer[4, closer] = np.log(length / 8)
        layer[5, closer] = angle
    return out.astype(np.float16)


def batch(x, y, z, idx, rng, device):
    rgb = torch.from_numpy(x[idx]).to(device).permute(0, 3, 1, 2).float() / 255
    truth = torch.from_numpy(y[idx]).to(device).float()
    grades = torch.from_numpy(z[idx]).to(device).permute(0, 3, 1, 2).float()
    tr, fy, fx = rng.integers(2, size=3).astype(bool)
    new, sign, det, m = field.basis(tr, fy, fx)
    if tr:
        rgb = rgb.transpose(-2, -1)
        truth = truth.transpose(-2, -1)
        grades = grades.transpose(-2, -1)
    for yes, axis in ((fy, -2), (fx, -1)):
        if yes:
            rgb = rgb.flip((axis,))
            truth = truth.flip((axis,))
            grades = grades.flip((axis,))
    take = np.argsort(new)
    truth = truth[:, take].contiguous()
    s = torch.as_tensor(sign[take], device=device, dtype=rgb.dtype)[None, :, None, None]
    truth[:, :, 2] *= s
    truth[:, :, 3] *= det * s
    truth[:, :, 5] *= det
    grades[:, :2] = torch.einsum(
        "ij,bjhw->bihw", torch.as_tensor(m, device=device, dtype=rgb.dtype), grades[:, :2]
    )
    gain = torch.as_tensor(
        rng.uniform(0.77, 1.22, (len(idx), 1, 1, 1)), device=device, dtype=rgb.dtype
    )
    bias = torch.as_tensor(
        rng.uniform(-0.07, 0.07, (len(idx), 3, 1, 1)), device=device, dtype=rgb.dtype
    )
    rgb[:, :3] = ((rgb[:, :3] * gain + bias).clamp(0, 1) - 0.45) / 0.25
    return rgb, truth, grades


def loss(raw, t, grade, mask):
    z = raw[:, :-2].reshape_as(t)
    e = z[:, :, :2]
    h = t[:, :, :2]
    area = F.max_pool2d(mask, 5, 2, 2)[:, None]
    p = e.sigmoid()
    pos = (h * area * F.softplus(-e) * (1 - p) ** 1.3).sum((0, 1, 3, 4)) / (area * h).sum(
        (0, 1, 3, 4)
    ).clamp_min(1)
    neg = (1 - h) ** 4 * area * F.softplus(e) * p**1.7
    hard = neg.transpose(1, 2).flatten(2).topk(72, dim=-1).values.mean((0, 2))
    neg = neg.sum((0, 1, 3, 4)) / (area.sum() * field.BINS).clamp_min(1)
    weight = t[:, :, 1:2] ** 2 * area
    reg = F.smooth_l1_loss(z[:, :, 2:], t[:, :, 2:], reduction="none", beta=0.10)
    reg = (reg * weight).sum((0, 1, 3, 4)) / weight.sum().clamp_min(1)
    surface = F.smooth_l1_loss(raw[:, -2:], grade[:, :2], reduction="none", beta=0.14)
    surface = (surface * grade[:, 2:3]).sum() / (2 * grade[:, 2:3].sum().clamp_min(1))
    return (
        (pos + 4 * neg + 1.1 * hard).sum()
        + reg @ raw.new_tensor([0.9, 1.6, 1.1, 0.75])
        + 1.5 * surface
    )


def train(steps):
    if (roster.OUT / "drawing-seal.json").exists():
        raise ValueError("This model has a sealed test")
    rng = np.random.default_rng(37031)
    torch.manual_seed(37031)
    torch.set_num_threads(3)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    xs = []
    ys = []
    zs = []
    rows = []
    for job in jobs():
        a, b = paths(*job)
        block = saved(b)
        if not block:
            continue
        with np.load(a) as f:
            xs.append(f["photos"])
            zs.append(f["grade"])
        ys.extend(target(r["valleys"]) for r in block)
        rows += block
    x, y, z = np.concatenate(xs), np.stack(ys), np.concatenate(zs)
    del xs, ys, zs
    ids = {r["roof"] for r in rows}
    unseen = {u for _, u in roster.previous.drawings()} | development.splits()["validation"]
    for area in ("scorer", "fresh"):
        unseen.update(q["id"] for block in saved(roster.files(area)[2]).values() for q in block)
    if ids & unseen or not development.splits()["train"].issubset(ids):
        raise ValueError(
            "Training roster overlaps a reserved roof or omits original training roofs"
        )
    positive = np.flatnonzero(y[:, :, 0].max((1, 2, 3)) > 0.3)
    rr = np.arange(len(x))
    model = ValleyNet()
    model.head = nn.Sequential(
        nn.Conv2d(28, 56, 3, padding=1), nn.ReLU(), nn.Conv2d(56, 6 * field.BINS + 2, 1)
    )
    with torch.no_grad():
        model.head[-1].bias.zero_()
        model.head[-1].bias[:-2].view(field.BINS, 6)[:, :2].fill_(-3.1)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0011, weight_decay=0.004)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00011)
    order = np.resize(rng.permutation(rr), steps * 9).reshape(steps, 9)
    losses = []
    for step in range(steps):
        idx = np.r_[order[step], rng.choice(positive, 13)]
        rgb, t, sl = batch(x, y, z, idx, rng, device)
        val = loss(model(rgb), t, sl, rgb[:, 3:4])
        opt.zero_grad(set_to_none=True)
        val.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
        opt.step()
        sch.step()
        if step % 150 == 0 or step == steps - 1:
            losses.append(round(float(val.detach().cpu()), 4))
            print("Detector", step + 1, losses[-1], flush=True)
    if steps * 9 < len(rr):
        raise ValueError("Detector has not seen all training windows")
    model = model.cpu().eval()
    torch.onnx.export(
        model,
        torch.zeros(2, 4, 96, 96),
        str(MODEL),
        input_names=["roof"],
        output_names=["branches"],
        dynamic_axes={"roof": {0: "batch"}, "branches": {0: "batch"}},
        opset_version=17,
        dynamo=False,
        external_data=False,
    )
    sample = field.inputs(x[:3])
    reference = model(torch.from_numpy(sample)).detach().numpy()
    if not np.allclose(
        field.session(MODEL).run(None, {"roof": sample})[0], reference, atol=1e-4, rtol=1e-4
    ):
        raise ValueError("Export did not reproduce training inference")
    atomic_json(
        roster.OUT / "detector-fit.json",
        dict(
            roofs=len(ids),
            windows=len(rows),
            positiveWindows=len(positive),
            steps=steps,
            seed=37031,
            initialization="random",
            trainingIds=sorted(ids),
            loss=losses,
            model=parent.first.digest(MODEL),
            scale=field.GSD,
            trainTiles=sorted({r["tile"] for r in rows}),
        ),
    )
    print("Fitted", len(ids), "roofs", len(x), "windows", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "train"))
    p.add_argument("--steps", type=int, default=2400)
    a = p.parse_args()
    if a.stage == "prepare":
        with ProcessPoolExecutor(7) as pool:
            list(pool.map(prepare, jobs()))
    else:
        train(a.steps)
