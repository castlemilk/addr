"""Learn where a crest enters and leaves adjoining buildings using training geography only."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
from PIL import Image
from shapely.geometry import LineString
from shapely.ops import split
from torch.nn import functional as F

from .. import joined_gable_field as model
from . import joined_gable_roofs as data

cases, old = data.cases, data.old


def targets(f, segments, cross):
    masks = np.zeros((4, model.H, model.W), "uint8")

    def stroke(k, s):
        p = np.rint(f.project(s)).astype("int32")
        cv2.line(masks[k], p[0], p[1], 1, 1)

    def dot(k, p):
        cv2.circle(masks[k], tuple(np.rint(f.project(p)).astype(int)), 0, 1, -1)

    for s in segments:
        stroke(0, s)
    for a, b in cross:
        stroke(1, a)
        stroke(1, b)
        dot(2, (a[1] + b[0]) * 0.5)
        dot(3, a[0])
        dot(3, b[1])
    fields = []
    for v, sigma in zip(masks, (0.32, 0.38, 0.48, 0.50), strict=True):
        values = (
            np.exp(
                -0.5 * (cv2.distanceTransform(1 - v, cv2.DIST_L2, 5) * f.resolution / sigma) ** 2
            )
            if v.any()
            else np.zeros_like(v)
        )
        fields.append(values)
    return f.x.astype("float16"), np.stack(fields).astype("float16"), int(bool(cross))


def real(r):
    cv2.setNumThreads(1)
    a, b = [cases.prior.footprint(r[k]) for k in ("sourceEave", "peerEave")]
    f = model.view(cases.image(r), a, b, r["g"], data.second(r))
    if not f:
        return None
    refs, all_lines = cases.reference(r)
    return targets(
        f, all_lines["source"] + all_lines["peer"], [(q["source"], q["peer"]) for q in refs]
    )


def divided(job):
    i, r = job
    cv2.setNumThreads(1)
    rng = np.random.default_rng(118871 + i)
    shell = cases.prior.footprint(r["eave"])
    g = r["metresPerPixel"]
    if shell is None:
        return None
    p = np.asarray(shell.minimum_rotated_rectangle.exterior.coords)
    edges = np.diff(p, axis=0)
    u = model.base.unit(edges[np.argmax(np.linalg.norm(edges, axis=1))])
    # Choose the synthetic partition from the exterior, before reading its ridge marks.
    angle = rng.choice([0.0, 0.0, 0.0, 0.18, -0.18, 0.5, -0.5, np.pi / 2])
    cs, sn = np.cos(angle), np.sin(angle)
    u = np.array([u[0] * cs - u[1] * sn, u[1] * cs + u[0] * sn])
    n = model.base.normal(u)
    vertices = np.asarray(shell.exterior.coords)
    origin = np.asarray(shell.centroid.coords[0])
    heights = (vertices - origin) @ u
    origin = origin + (heights.min() + rng.uniform(0.32, 0.68) * np.ptp(heights)) * u
    edge = LineString([origin - 1600 * n, origin + 1600 * n])
    halves = [p for p in split(shell, edge).geoms if p.area * g * g > 15]
    if len(halves) != 2:
        return None
    a, b = sorted(halves, key=lambda q: np.asarray(q.centroid.coords[0]) @ u)
    rr = dict(tile=r["spatialGroup"], window=r["window"], g=g)
    with Image.open(r["image"]["path"]) as im:
        f = model.view(im, a, b, g, data.second(rr))
    if not f:
        return None
    raw = cases.surveyed_crests(np.asarray(cases.meshes(r["spatialGroup"])[r["id"]]))["ridge"]
    segments = [np.asarray(v) * [1, -1] + np.asarray(r["pixelOrigin"]) * g for v in raw]
    cross = []
    for s in segments:
        if len(s) != 2:
            continue
        z = sorted(s, key=lambda q: q @ u)
        a0, b1 = z
        cut = (np.asarray(z) - origin * g) @ u
        if cut[0] >= 0 or cut[1] <= 0:
            continue
        joint = a0 - cut[0] * (b1 - a0) / (cut[1] - cut[0])
        if min(np.linalg.norm(a0 - joint), np.linalg.norm(b1 - joint)) >= 2:
            cross.append((np.stack([a0, joint]), np.stack([joint, b1])))
    return targets(f, segments, cross)


def fit():
    real_roofs = cases.records("train")
    aux = old.read(data.previous.PARENT / "surface-training-photos.json")
    # The auxiliary examples are separate photographed roofs. The virtual cut changes only the outlines.
    with ProcessPoolExecutor(6) as pool:
        actual = [a for a in pool.map(real, real_roofs, chunksize=4) if a is not None]
        extra = [a for a in pool.map(divided, enumerate(aux), chunksize=5) if a is not None]
    groups = []
    for arr in (actual, extra):
        groups.append([[q for q in arr if q[2] == v] for v in (0, 1)])
    torch.manual_seed(91319)
    rng = np.random.default_rng(91319)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    net = model.GableField().to(dev)
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.008)
    steps = 680
    print(
        "actual and auxiliary pairs by class", [[len(q) for q in gr] for gr in groups], flush=True
    )
    for step in range(steps):
        bx = []
        by = []
        bp = []
        for idx in range(10):
            # Six actual, four auxiliary views. Most batches include real non-crossing roofs.
            rows = groups[int(idx >= 6)][idx % 2]
            x, y, p = rows[rng.integers(len(rows))]
            x = x.copy()
            y = y.copy()
            if rng.random() < 0.5:
                x = x[:, ::-1]
                y = y[:, ::-1]
            if rng.random() < 0.5:
                x = x[:, :, ::-1].copy()
                y = y[:, :, ::-1]
                x[[6, 7]] = x[[7, 6]]
            if rng.random() < 0.28:
                x[3:6] = x[0:3]
            # Vary photos independently while leaving registered geometry intact.
            for ch in (slice(0, 3), slice(3, 6)):
                x[ch] = np.clip(x[ch] * rng.uniform(0.8, 1.18) + rng.uniform(-0.10, 0.10), -1, 1)
            dx, dy = rng.integers(-4, 5, 2)
            bx.append(np.roll(x, (dy, dx), axis=(1, 2)))
            by.append(np.roll(y, (dy, dx), axis=(1, 2)))
            bp.append(p)
        x = torch.from_numpy(np.stack(bx).astype("float32")).to(dev)
        y = torch.from_numpy(np.stack(by).astype("float32")).to(dev)
        flag = torch.tensor(bp, device=dev, dtype=x.dtype)
        pred, logit = net(x)
        prob = pred.sigmoid()
        weight = (0.36 + 0.64 * x[:, 6:8].amax(1, keepdim=True)) * (1 + 14 * y)
        ce = (
            F.binary_cross_entropy_with_logits(pred, y, reduction="none") * weight
        ).sum() / weight.sum()
        dice = (2 * (prob * y).sum((0, 2, 3)) + 2) / ((prob + y).sum((0, 2, 3)) + 2)
        loss = (
            ce + 0.55 * (1 - dice).mean() + 0.28 * F.binary_cross_entropy_with_logits(logit, flag)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        if step in (409, 559):
            opt.param_groups[0]["lr"] *= 0.35
        if (step + 1) % 100 == 0:
            print(step + 1, round(float(loss.detach().cpu()), 4), flush=True)
    path = data.OUT / "gable-field.npz"
    np.savez_compressed(path, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})
    old.corpus.save(
        data.OUT / "field.json",
        dict(
            sha256=data.sha(path),
            registeredPairs=len(real_roofs),
            actualPairs=len(actual),
            actualCrossing=sum(q[2] for q in actual),
            auxiliaryRoofs=len(extra),
            auxiliaryCrossing=sum(q[2] for q in extra),
            steps=steps,
            seed=91319,
        ),
    )


if __name__ == "__main__":
    fit()
