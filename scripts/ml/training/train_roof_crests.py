"""Edit a copy of direct v8's actual parameters to predict ridge, hip and summit locations."""

import argparse
import copy
import json
import math
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..direct_valleys import REGISTRATION as PARENT
from ..direct_valleys import SIDE, inputs
from ..scene_training import atomic_json
from .prepare_direct_valleys import digest, input_hash
from .prepare_roof_crests import KINDS, WORK, jobs
from .train_direct_valleys import GRID, ValleyNet, loss_fn, state_hash, target

SEED = 9317
# Each line kind has the original eight detectors. The summit has a heatmap and two sub-cell offsets.
OUTPUTS = 19


def parent():
    card = json.loads(PARENT.read_bytes())
    path = PARENT.with_name(card["trainingFile"])
    if digest(path) != card["trainingCheckpointSha256"]:
        raise ValueError("The editable parent weights changed")
    net = ValleyNet().eval()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    if state_hash(net) != card["stateSha256"]:
        raise ValueError("The parent tensors differ from the registered network")
    return net, card


def edit_head(net):
    layer = nn.Conv2d(28, OUTPUTS, 1)
    # Reassign the existing valley-centre/shaft/tip filters to each crest class before editing.
    rows = [*range(8), *range(8), 2, 6, 7]
    with torch.no_grad():
        layer.weight.copy_(net.head.weight[rows])
        layer.bias.copy_(net.head.bias[rows])
    net.head = layer
    net.detail.requires_grad_(False)
    return net


def point_target(points, mask):
    t = np.zeros((5, GRID, GRID), np.float32)
    if points is None:
        return t
    t[4] = cv2.dilate((mask[1::2, 1::2] > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    y, x = np.mgrid[:GRID, :GRID]
    for p in points:
        px, py = (np.asarray(p) - 0.5) / 2
        dx, dy = px - x, py - y
        d = dx**2 + dy**2
        h = np.exp(-d / (2 * 0.9**2))
        take = (d < 2.25) & (h > t[0])
        t[1, take], t[2, take] = dx[take], dy[take]
        t[3, take] = h[take]
        t[0] = np.maximum(t[0], h)
    return t


class Dataset:
    def __init__(self, split):
        self.chips, self.targets, self.types = [], [], []
        self.ids, self.sources = set(), {}
        self.counts = {key: 0 for key in (*KINDS, "apex")}
        self.surveyed = 0
        for job in sorted(jobs(split)):
            with np.load(WORK / split / ("-".join(job) + ".npz"), allow_pickle=False) as pack:
                chips, raw, country = pack["chips"], str(pack["rows"]), str(pack["country"])
                self.sources["/".join(job)] = input_hash(chips, raw)
                for chip, row in zip(chips, json.loads(raw), strict=True):
                    ident = (country, row["id"])
                    if ident in self.ids:
                        raise ValueError(f"Duplicate physical roof {ident}")
                    self.ids.add(ident)
                    self.chips.append(chip)
                    mask = chip[..., 3]
                    labels = [
                        target(dict(lines=row[k], negatives=row["known"]), country == "bern", mask)
                        for k in KINDS
                    ]
                    self.targets.append(
                        np.concatenate([*labels, point_target(row["apex"], mask)]).astype(
                            np.float16
                        )
                    )
                    self.types.append(bool(row["ridge"] or row["hip"]))
                    self.surveyed += row["apex"] is not None
                    for k in self.counts:
                        self.counts[k] += len(row[k] or [])
        self.chips = np.stack(self.chips)
        self.targets = np.stack(self.targets)
        self.types = np.array(self.types)

    def batch(self, ids, device):
        return torch.from_numpy(inputs(self.chips[ids])).to(device), torch.from_numpy(
            self.targets[ids].astype(np.float32)
        ).to(device)

    def receipt(self):
        return dict(
            roofs=len(self.chips),
            apexEligibleRoofs=self.surveyed,
            marks=self.counts,
            inputs=self.sources,
        )


def augment(x, y, rng):
    angle = rng.uniform(-np.pi, np.pi)
    c, s = math.cos(angle), math.sin(angle)
    sign = rng.choice([-1.0, 1.0])
    zoom = rng.uniform(0.88, 1.12)
    # B maps native directions into the augmented image; the image sampler uses its inverse.
    a = x.new_tensor(
        [
            [c / zoom, s / zoom, rng.uniform(-0.05, 0.05)],
            [-sign * s / zoom, sign * c / zoom, rng.uniform(-0.05, 0.05)],
        ]
    ).expand(len(x), -1, -1)

    def warp(v):
        return F.grid_sample(v, F.affine_grid(a, v.shape, align_corners=False), align_corners=False)

    x = warp(x)
    for i in (0, 10):
        y[:, i + 3 : i + 8] *= y[:, i + 8 : i + 9]
    y[:, 21:23] *= y[:, 23:24]
    y = warp(y)
    for i in (0, 10):
        y[:, i + 3 : i + 8] /= y[:, i + 8 : i + 9].clamp_min(0.001)
        u, v = y[:, i + 3].clone(), y[:, i + 4].clone()
        y[:, i + 3] = math.cos(2 * angle) * u - sign * math.sin(2 * angle) * v
        y[:, i + 4] = math.sin(2 * angle) * u + sign * math.cos(2 * angle) * v
        y[:, i + 5] += math.log(zoom)
    y[:, 21:23] /= y[:, 23:24].clamp_min(0.001)
    for i in (6, 16, 21):
        u, v = y[:, i].clone(), y[:, i + 1].clone()
        y[:, i] = zoom * (c * u - sign * s * v)
        y[:, i + 1] = zoom * (s * u + sign * c * v)
    x[:, :3] = x[:, :3] * float(rng.uniform(0.78, 1.22)) + float(rng.uniform(-0.36, 0.36))
    return x, y


def loss(out, y):
    ridges = loss_fn(out[:, :8], y[:, :10])
    hips = loss_fn(out[:, 8:16], y[:, 10:20])
    h, valid = y[:, 20], y[:, 24]
    p = out[:, 16].sigmoid()
    pos = h.square() * valid
    neg = (1 - h).pow(4) * valid
    point_heat = (pos * (1 - p) * F.softplus(-out[:, 16])).sum() / pos.sum().clamp_min(1)
    point_heat += 5 * (neg * p.square() * F.softplus(out[:, 16])).sum() / neg.sum().clamp_min(1)
    weights = y[:, 23:24]
    offsets = (
        weights * F.smooth_l1_loss(out[:, 17:19], y[:, 21:23], beta=0.32, reduction="none")
    ).sum() / (2 * weights.sum().clamp_min(1))
    return 0.5 * (ridges + hips) + 0.7 * point_heat + 0.3 * offsets


def rewrite_filters(net, corpus, device, rng):
    """Solve a regularised update to seven 1×1 kernels and biases on labelled training activations."""
    rows = ((0, 0, 9), (1, 1, 9), (2, 2, 9), (8, 10, 19), (9, 11, 19), (10, 12, 19), (16, 20, 24))
    design = {j: [[], []] for j, _, _ in rows}
    captured = []

    def capture(_, args):
        captured.append(args[0].detach().cpu().numpy().transpose(0, 2, 3, 1))

    hook = net.head.register_forward_pre_hook(capture)
    try:
        net.eval()
        ids = rng.choice(len(corpus.chips), min(384, len(corpus.chips)), False)
        with torch.no_grad():
            for chunk in np.array_split(ids, math.ceil(len(ids) / 24)):
                net(torch.from_numpy(inputs(corpus.chips[chunk])).to(device))
                feat = captured.pop()
                for f, idx in zip(feat, chunk, strict=True):
                    labels = corpus.targets[idx]
                    for j, k, valid in rows:
                        for group, at in enumerate(
                            ((labels[k] < 0.03) & (labels[valid] > 0.5), labels[k] > 0.57)
                        ):
                            choices = np.flatnonzero(at)
                            if len(choices):
                                take = rng.choice(choices, min(18, len(choices)), False)
                                design[j][group].append(f.reshape(-1, 28)[take])
    finally:
        hook.remove()
    edits = []
    for j, _, _ in rows:
        neg, pos = (np.concatenate(group) for group in design[j])
        xx = np.concatenate([neg, pos]).astype(np.float64)
        xx = np.column_stack([xx, np.ones(len(xx))])
        yy = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
        samples = np.r_[np.full(len(neg), 0.75 / len(neg)), np.full(len(pos), 0.25 / len(pos))]
        prior = np.r_[net.head.weight[j].detach().cpu().flatten().numpy(), net.head.bias[j].item()]
        beta = prior.copy()
        penalty = np.diag([0.025] * 28 + [0.004])
        for _ in range(7):
            prob = 1 / (1 + np.exp(-np.clip(xx @ beta, -25, 25)))
            hess = (xx.T * (samples * prob * (1 - prob))) @ xx + penalty
            grad = xx.T @ (samples * (prob - yy)) + penalty @ (beta - prior)
            beta -= np.linalg.solve(hess, grad)
        with torch.no_grad():
            net.head.weight[j, :, 0, 0].copy_(net.head.weight.new_tensor(beta[:-1]))
            net.head.bias[j] = float(beta[-1])
        edits.append(
            dict(
                output=j,
                positive=len(pos),
                background=len(neg),
                deltaL2=float(np.linalg.norm(beta - prior)),
                biasBefore=float(prior[-1]),
                biasAfter=float(beta[-1]),
            )
        )
    return edits


def train(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    data, val = Dataset("train"), Dataset("validation")
    if data.ids & val.ids:
        raise ValueError("A physical roof crossed the fitting boundary")
    original, card = parent()
    net = edit_head(copy.deepcopy(original)).to(device)
    initial = state_hash(net)
    edits = rewrite_filters(net, data, device, rng)
    rewritten = state_hash(net)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    p
                    for k, p in net.named_parameters()
                    if not k.startswith("head.") and p.requires_grad
                ],
                "lr": args.lr * 0.55,
            },
            {"params": net.head.parameters(), "lr": args.lr},
        ],
        weight_decay=0.004,
    )
    pos, neg = np.flatnonzero(data.types), np.flatnonzero(~data.types)
    vid = rng.choice(len(val.chips), min(420, len(val.chips)), False)

    def validation():
        net.eval()
        with torch.no_grad():
            return sum(
                loss(net(x), y).item() * len(x)
                for x, y in (
                    val.batch(sub, device)
                    for sub in np.array_split(vid, math.ceil(len(vid) / args.batch))
                )
            ) / len(vid)

    best = math.inf
    history = []
    print(
        "fit",
        data.counts,
        "validation",
        val.counts,
        device,
        "after kernel edit",
        validation(),
        flush=True,
    )
    for epoch in range(args.epochs):
        ts = time.monotonic()
        rate = args.lr * (0.1 + 0.9 * (1 + math.cos(math.pi * epoch / args.epochs)) / 2)
        optimizer.param_groups[0]["lr"] = rate * 0.55
        optimizer.param_groups[1]["lr"] = rate
        net.train()
        net.detail.eval()
        running = torch.zeros((), device=device)
        n = int(args.batch * 0.83)
        for _ in range(args.steps):
            idx = np.r_[rng.choice(pos, n), rng.choice(neg, args.batch - n)]
            x, y = augment(*data.batch(idx, device), rng)
            optimizer.zero_grad(set_to_none=True)
            value = loss(net(x), y)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            optimizer.step()
            running += value.detach()
        vl = validation()
        if not np.isfinite(vl):
            raise FloatingPointError("Non-finite development loss")
        rec = dict(
            epoch=epoch + 1,
            train=running.item() / args.steps,
            validation=vl,
            seconds=round(time.monotonic() - ts, 2),
        )
        history.append(rec)
        if vl < best:
            best = vl
            dest = WORK / "edited.pt"
            tmp = dest.with_suffix(".tmp")
            torch.save(
                dict(
                    state={k: v.cpu() for k, v in net.state_dict().items()},
                    epoch=epoch + 1,
                    parentStateSha256=card["stateSha256"],
                ),
                tmp,
            )
            os.replace(tmp, dest)
        print(json.dumps(rec), flush=True)
    selected = torch.load(WORK / "edited.pt", map_location="cpu", weights_only=True)
    net.cpu().load_state_dict(selected["state"])
    changes = {}
    for name, param in net.named_parameters():
        before = dict(original.named_parameters()).get(name)
        if before is not None and before.shape == param.shape:
            diff = param.detach() - before.detach()
            changes[name] = dict(
                changed=int(torch.count_nonzero(diff)),
                count=diff.numel(),
                deltaL2=float(diff.norm()),
            )
    atomic_json(
        WORK / "fit.json",
        dict(
            parentStateSha256=card["stateSha256"],
            parentFileSha256=card["trainingCheckpointSha256"],
            initialCopiedState=initial,
            afterKernelEdit=rewritten,
            editedState=state_hash(net),
            epoch=selected["epoch"],
            seed=SEED,
            settings=vars(args),
            kernelEdits=edits,
            changedInheritedParameters=changes,
            history=history,
            train=data.receipt(),
            validation=val.receipt(),
        ),
    )


class Release(nn.Module):
    def __init__(self, base, crests):
        super().__init__()
        self.valleys = base
        self.crests = crests

    def forward(self, roof):
        return self.valleys(roof), self.crests(roof)


def export():
    base, card = parent()
    edited = edit_head(copy.deepcopy(base))
    stored = torch.load(WORK / "edited.pt", weights_only=True, map_location="cpu")
    edited.load_state_dict(stored["state"])
    if (
        stored["parentStateSha256"] != card["stateSha256"]
        or state_hash(edited) != json.loads((WORK / "fit.json").read_bytes())["editedState"]
    ):
        raise ValueError("Edited checkpoint provenance changed")
    model = Release(base, edited).eval()
    pending = WORK / "release.tmp.onnx"
    torch.onnx.export(
        model,
        torch.zeros(1, 4, SIDE, SIDE),
        str(pending),
        dynamo=False,
        opset_version=17,
        input_names=["roof"],
        output_names=["valleys", "crests"],
        dynamic_axes={k: {0: "batch"} for k in ("roof", "valleys", "crests")},
    )
    os.replace(pending, WORK / "candidate.onnx")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=54)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.0016)
    p.add_argument("--export-only", action="store_true")
    args = p.parse_args()
    if not args.export_only:
        train(args)
    export()
