"""Train a within-roof ranking loss with a null slot on real complete outlines."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import roof_section_rank as net
from .predict_shadow_eaves import write
from .section_rank_data import OUT, bank, digest, train_table


def fit(x, y, count, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(count)
    starts = np.r_[0, np.cumsum(count)[:-1]]
    group = np.repeat(np.arange(n), count)
    precision, recall = y.T
    good = (precision >= 0.65) & (recall >= 0.65)
    # Reward full matches, then supported shorter sections, then abstain.
    quality = precision * recall / (np.maximum(0.01, precision + recall - precision * recall))
    credit = np.where(
        good, 0.6 + quality, np.where((precision >= 0.8) & (recall >= 0.35), quality * 0.38, 0.0)
    )
    denom = np.add.reduceat(credit**3, starts)
    target = (credit**3) / np.maximum(denom[group], 1e-7)
    weight = np.where(np.maximum.reduceat(good, starts), 6.0, np.where(denom > 0, 2.0, 1.0))
    data = torch.from_numpy(x)
    a = torch.tensor(target, dtype=torch.float32)
    b = torch.tensor(
        np.clip((precision - 0.45) / 0.38, 0, 1) * np.clip(recall / 0.6, 0, 1), dtype=torch.float32
    )
    wt = torch.tensor(weight, dtype=torch.float32)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 80),
        nn.SiLU(),
        nn.Dropout(0.23),
        nn.Linear(80, 32),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(32, 2),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.035)
    for epoch in range(16):
        order = rng.permutation(n)
        for ids in np.array_split(order, 1 + n // 192):
            sz = count[ids]
            ng = len(ids)
            batch = np.repeat(np.arange(ng), sz)
            idx = starts[ids][batch] + np.arange(len(batch)) - np.repeat(np.cumsum(sz) - sz, sz)
            i = torch.from_numpy(idx)
            g = torch.from_numpy(batch)
            z = model(data.index_select(0, i))
            logits = z[:, 0].clamp(-18, 18)
            total = torch.zeros(ng).index_add_(0, g, logits.exp())
            reward = torch.zeros(ng).index_add_(0, g, logits * a[i])
            loss = ((torch.log1p(total) - reward) * wt[ids]).mean()
            aux = nn.functional.binary_cross_entropy_with_logits(
                z[:, 1], b[i], pos_weight=torch.tensor(18.0)
            )
            opt.zero_grad(set_to_none=True)
            (loss + aux * 3).backward()
            opt.step()
        if epoch in (7, 13):
            for param in opt.param_groups:
                param["lr"] *= 0.4
    model.eval()
    ck = {}
    for j, layer in enumerate(layer for layer in model if isinstance(layer, nn.Linear)):
        ck["w" + str(j)] = layer.weight.detach().numpy().T.copy()
        ck["b" + str(j)] = layer.bias.detach().numpy()
    return ck, model


def train():
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True, parents=True)
    splits = bank.split_check()
    raw, y, count, stats = train_table()
    x = net.inputs(raw)
    mean = x.mean(0)
    scale = 1 / np.maximum(x.std(0), 0.002)
    x = np.clip((x - mean) * scale, -5, 5)
    print(stats, "groups", len(count), flush=True)
    weights = {}
    for seed in (614, 1012, 1821):
        ck, model = fit(x, y, count, seed)
        ck.update(mean=mean, scale=scale)
        path = OUT / f"choice-{seed}.npz"
        np.savez_compressed(path, **ck)
        with np.load(path) as z:
            np.testing.assert_allclose(
                net.predict(raw[:2000], dict(z)),
                model(torch.from_numpy(x[:2000])).detach().numpy(),
                atol=3e-5,
            )
        weights[path.name] = digest(path)
        print(seed, "verified", flush=True)
    write(
        OUT / "rank.json",
        dict(
            splits=splits,
            stats=stats,
            weights=weights,
            code=digest(Path(net.__file__)),
            train=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    train()
