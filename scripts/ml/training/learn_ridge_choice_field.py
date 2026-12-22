"""Fine-tune the joined-roof pixel network on geographically separate annotated roof pairs."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .. import ridge_choice_field as sensor
from . import ridge_selection_roofs as data
from . import train_vicmap_fold_field as pretrained

cases, old = data.cases, data.old


def example(r):
    cv2.setNumThreads(1)
    im = cases.image(r)
    a, b = [cases.prior.footprint(r[k]) for k in ("sourceEave", "peerEave")]
    frame = sensor.view(im, a, b, r["g"])
    refs, labels = cases.reference(r)
    raw = np.zeros((4, *frame["mask"].shape), "uint8")

    def points(p):
        return np.rint((p / r["g"] - frame["origin"]) * frame["scale"]).astype("int32")

    def segment(k, p):
        pts = points(p)
        cv2.polylines(raw[k], [pts], False, 1, 1)
        return pts

    for k in ("source", "peer"):
        for p in labels[k]:
            xy = segment(0, p)
            for x in xy:
                cv2.circle(raw[3], tuple(x), 0, 1, -1)
    for ref in refs:
        for p in (ref["source"], ref["peer"]):
            segment(1, p)
        for remote in (ref["source"][0], ref["peer"][1]):
            cv2.circle(raw[2], tuple(points(remote)), 0, 1, -1)

    def field(mask, sigma):
        if not mask.any():
            return np.zeros(mask.shape, "float32")
        d = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5) * r["g"] / frame["scale"]
        return np.exp(-0.5 * (d / sigma) ** 2)

    y = np.stack([field(m, s) for m, s in zip(raw, (0.32, 0.37, 0.46, 0.43), strict=True)])
    return frame["x"].astype("float16"), y.astype("float16"), len(refs)


def fit():
    source = cases.records("train")
    with ProcessPoolExecutor(6) as pool:
        samples = list(pool.map(example, source, chunksize=2))
    torch.manual_seed(723812)
    rng = np.random.default_rng(723812)
    torch.set_num_threads(3)
    device = pretrained.device()
    net = sensor.network()
    weights = pretrained.network().cpu().state_dict()
    w = weights["fine.0.weight"]
    weights["fine.0.weight"] = torch.cat([w, torch.zeros_like(w[:, :1])], dim=1)
    weights["head.weight"][1] = weights["head.weight"][0].clone()
    weights["head.bias"][1] = weights["head.bias"][0].clone()
    net.load_state_dict(weights)
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0011, weight_decay=0.006)
    pos = [i for i, (_, _, v) in enumerate(samples) if v]
    neg = [i for i, (_, _, v) in enumerate(samples) if not v]
    losses = []
    steps = 450
    for step in range(steps):
        px = []
        py = []
        for i in np.r_[rng.choice(pos, 4), rng.choice(neg, 4)]:
            x, y, _ = samples[i]
            k = int(rng.integers(4))
            x = np.rot90(x, k, axes=(-2, -1))
            y = np.rot90(y, k, axes=(-2, -1))
            if rng.uniform() < 0.5:
                x = x[:, :, ::-1]
                y = y[:, :, ::-1]
            px.append(x)
            py.append(y)
        x = torch.as_tensor(np.stack(px).astype("float32"), device=device)
        y = torch.as_tensor(np.stack(py).astype("float32"), device=device)
        yh = net(x)[:, :4]
        w = (1 + 12 * y) * (0.24 + 0.76 * (x[:, 5:6] > -0.10))
        cost = F.binary_cross_entropy_with_logits(yh, y, reduction="none")
        p = yh.sigmoid()
        dice = (2 * (p * y).sum((0, 2, 3)) + 2) / ((p + y).sum((0, 2, 3)) + 2)
        loss = (cost * w).sum() / w.sum() + 0.45 * (1 - dice).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if step in (269, 369):
            opt.param_groups[0]["lr"] *= 0.33
        if (step + 1) % 75 == 0:
            print(step + 1, round(float(np.mean(losses[-35:])), 4), flush=True)
    path = data.OUT / "joined-field.npz"
    np.savez_compressed(path, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})
    old.corpus.save(
        data.OUT / "field.json",
        dict(
            weights=data.sha(path),
            pairs=len(source),
            crossingPairs=len(pos),
            steps=steps,
            parentField=data.sha(pretrained.OUT / "fold-field.npz"),
            registration=data.sha(data.PARENT / "registration.json"),
            seed=723812,
        ),
    )


if __name__ == "__main__":
    fit()
