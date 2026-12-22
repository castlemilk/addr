"""Learn both ends and rank rival junctions on the same photographed fold."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .. import wing_junction_choice as model
from .small_eave_returns import digest, read, write
from .train_wing_junction_choice import WORK


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(5, 16, 5, stride=2, padding=2),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(48 * 3 * 5, 112),
            nn.LayerNorm(112),
            nn.SiLU(),
            nn.Linear(112, 7),
        )

    def forward(self, x):
        gray = x[:, :3].mean(1, keepdim=True)
        enhanced = (gray - gray.mean((2, 3), keepdim=True)) / (
            0.065 + gray.std((2, 3), keepdim=True, unbiased=False)
        )
        out = self.encoder(torch.cat((x, enhanced.clamp(-4, 4)), 1))
        return torch.cat((out[:, :3], 0.65 * out[:, 3:].tanh()), 1)


def bank(records, part):
    xs, ys, pairs = [], [], []
    rng = np.random.default_rng(482)
    start = 0
    for row in records:
        if row["part"] != part:
            continue
        with np.load(WORK / "strips" / part / (row["id"] + ".npz")) as f:
            x, y, group = f["x"], f["y"], f["group"]
        for j in np.unique(group[group >= 0]):
            high = np.flatnonzero((group == j) & (y[:, 1] > 0.56))
            low = np.flatnonzero((group == j) & (y[:, 1] < 0.24))
            if len(high) and len(low):
                pairs.append(start + np.column_stack((rng.choice(high, 16), rng.choice(low, 16))))
        start += len(x)
        xs.append(x)
        ys.append(y)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(pairs)


def fit():
    torch.manual_seed(22814)
    torch.set_num_threads(4)
    records = read(WORK / "training-roofs.json")
    x, y, pairs = bank(records, "fit")
    vx, vy, vpairs = bank(records, "validation")
    rng = np.random.default_rng(22814)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    net = Selector().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0011, weight_decay=0.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 2300, eta_min=0.00008)
    pos = np.flatnonzero(y[:, 0] > 0.5)
    neg = np.flatnonzero(y[:, 0] < 0.5)

    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(device)

    def input_x(a):
        return tensor(a.transpose(0, 3, 1, 2)).float() / 255

    valid = rng.choice(len(vx), min(6000, len(vx)), replace=False)
    validation_pairs = vpairs[rng.choice(len(vpairs), min(2000, len(vpairs)), replace=False)]
    ix = np.r_[valid, validation_pairs.ravel()]
    history = []
    best = -np.inf
    for step in range(2300):
        ij = pairs[rng.choice(len(pairs), 32)]
        pick = np.r_[rng.choice(neg, 64), rng.choice(pos, 32), ij[:, 0], ij[:, 1]]
        a = input_x(x[pick])
        t = tensor(y[pick].copy())
        if rng.random() < 0.5:
            a = a.flip([3])
            t[:, 2:6] = t[:, [4, 5, 2, 3]] * tensor(np.array([-1, 1, -1, 1], dtype="f4"))
        if rng.random() < 0.5:
            a = a.flip([2])
            t[:, [3, 5]] *= -1
        a[:, :3] = (a[:, :3] * rng.uniform(0.82, 1.18) + rng.uniform(-0.07, 0.07)).clamp(0, 1)
        out = net(a)
        roles = F.binary_cross_entropy_with_logits(out[:, 0], t[:, 0])
        position = F.binary_cross_entropy_with_logits(out[:, 1], t[:, 1])
        hit = F.binary_cross_entropy_with_logits(out[:, 2], t[:, 6])
        shift = (
            F.smooth_l1_loss(out[:, 3:], t[:, 2:6], reduction="none", beta=0.075).mean(1) * t[:, 0]
        ).sum() / t[:, 0].sum().clamp(min=1)
        ranking = F.softplus(0.85 - out[96:128, 1] + out[128:, 1]).mean()
        loss = roles + position + hit + 2.8 * shift + 0.65 * ranking
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if (step + 1) % 460 == 0:
            with torch.no_grad():
                net.eval()
                pred = np.concatenate(
                    [
                        net(input_x(vx[j])).cpu().numpy()
                        for j in np.array_split(ix, int(np.ceil(len(ix) / 256)))
                    ]
                )
                a0 = pred[: len(valid)]
                v = vy[valid]
                rank = pred[len(valid) :, 1].reshape(-1, 2)
                accuracy = float((rank[:, 0] > rank[:, 1]).mean())
                from sklearn.metrics import average_precision_score

                ap = float(average_precision_score(v[:, 6], a0[:, 2]))
                quality = float(average_precision_score(v[:, 1] > 0.55, a0[:, 1]))
                residual = float(abs(a0[v[:, 0] > 0, 3:] - v[v[:, 0] > 0, 2:6]).mean())
                score = ap + quality + accuracy - residual
                record = dict(
                    step=step + 1,
                    matchedAP=ap,
                    endpointAP=quality,
                    betterJunctionWon=accuracy,
                    meanNormalizedResidual=residual,
                )
                print(record, flush=True)
                history.append(record)
                if score > best:
                    best = score
                    torch.save(net.state_dict(), WORK / "strip-selector.pt")
                net.train()
    net.load_state_dict(
        torch.load(WORK / "strip-selector.pt", map_location=device, weights_only=True)
    )
    net = net.cpu().eval()
    target = WORK / "selector.onnx"
    sample = torch.rand(4, 4, model.ROWS, model.COLS)
    torch.onnx.export(
        net,
        sample,
        str(target),
        input_names=["strip"],
        output_names=["prediction"],
        dynamic_axes={"strip": {0: "batch"}, "prediction": {0: "batch"}},
        dynamo=False,
        opset_version=17,
    )
    from ..roof_line_field import _session

    sha = digest(target)
    expected = net(sample).detach().numpy()
    np.testing.assert_allclose(
        _session(target, sha).run(None, {"strip": sample.numpy()})[0],
        expected,
        atol=0.00003,
        rtol=0.00003,
    )
    write(
        WORK / "training.json",
        dict(
            weights=sha,
            roster=digest(WORK / "training-roofs.json"),
            fitRoofs=sum(r["part"] == "fit" for r in records),
            validationRoofs=sum(r["part"] == "validation" for r in records),
            fitSamples=len(x),
            validationSamples=len(vx),
            withinValleyComparisons=len(pairs),
            validation=history,
        ),
    )


if __name__ == "__main__":
    fit()
