"""Train a directional optical test on neighbouring roofs separate from the finite-choice training."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .. import ridge_pair_strips as model
from . import learn_ridge_selection as selector
from . import ridge_selection_roofs as data

old, cases, base = data.old, data.cases, selector.model.base


def sample(job):
    i, r = job
    cv2.setNumThreads(1)
    rng = np.random.default_rng(11341 + i)
    im = cases.image(r)
    refs, _ = cases.reference(r)
    _, fwd = selector.parent.possible(r, im)
    _, back = selector.parent.possible(selector.parent.reverse(r), im)
    pool, ranks = base.reconcile(
        fwd,
        base.confidence(base.scores(fwd)),
        back,
        base.confidence(base.scores(back)),
        base.base.paths(r["sourceLines"], r["g"]),
    )
    previous = sorted(range(len(pool)), key=lambda j: -ranks[j])
    options = previous[:18]
    if len(previous) > 18:
        options.extend(
            rng.choice(previous[18:], min(36, len(previous) - 18), replace=False).tolist()
        )
    paths = [np.stack([pool[j].near, pool[j].far]) for j in options]
    for m in refs:
        a, b = m["source"], m["peer"]
        p = np.stack([a, b])
        direction = base.unit(b[1] - b[0])
        normal = base.normal(direction)
        for offset in (0, 0.11, -0.11, 0.28, -0.28, 0.52, -0.52, 0.9, -0.9, 1.5, -1.5):
            paths.append(p + normal * offset)
        for arm, lo, hi in ((0, 0, 1), (1, 1, 0)):
            for frac in (0.35, 0.6, 0.78, 1.24, 1.55):
                s = p.copy()
                s[arm, lo] = s[arm, hi] + (s[arm, lo] - s[arm, hi]) * frac
                paths.append(s)
    if not paths:
        return None
    _, ids = np.unique(
        np.round(np.asarray(paths).reshape(-1, 8) / 0.045).astype(int), axis=0, return_index=True
    )
    paths = np.asarray(paths)[np.sort(ids)]
    pack = selector.model.Choices(
        [base.Proposal(a, b, 0, None, None, None, None) for a, b in paths], None, None, None
    )
    lab = selector.lane_targets(pack, refs)
    other = selector.model.Choices(
        [base.Proposal(b[::-1], a[::-1], 0, None, None, None, None) for a, b in paths],
        None,
        None,
        None,
    )
    reverse = [dict(source=m["peer"][::-1], peer=m["source"][::-1]) for m in refs]
    opposite = selector.lane_targets(other, reverse)
    labels = np.column_stack([lab[:, 0], lab[:, 1], 1 - opposite[:, 2], 1 - lab[:, 2]]).astype(
        "float32"
    )
    return model.strips(im, paths, r["g"]), labels


def fit():
    rows = cases.records("train")
    with ProcessPoolExecutor(6) as pool:
        examples = [v for v in pool.map(sample, enumerate(rows), chunksize=3) if v is not None]
    x = np.concatenate([a for a, _ in examples])
    y = np.concatenate([v for _, v in examples])
    rng = np.random.default_rng(85334)
    torch.manual_seed(85334)
    torch.set_num_threads(2)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    net = model.StripNetwork().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0013, weight_decay=0.012)
    pos = np.flatnonzero(y[:, 0] > 0.5)
    miss = np.flatnonzero((y[:, 0] < 0.5) & (y[:, 1] > 0.18))
    neg = np.flatnonzero((y[:, 0] < 0.5) & (y[:, 1] <= 0.18))
    steps = 650
    for k in range(steps):
        ids = np.r_[rng.choice(pos, 20), rng.choice(miss, 14), rng.choice(neg, 22)]
        a = x[ids].copy()
        labels = y[ids].copy()
        flip = rng.random(len(a)) < 0.5
        a[flip] = a[flip, ::-1, ::-1]
        labels[flip] = labels[flip][:, [0, 1, 3, 2]]
        flip = rng.random(len(a)) < 0.5
        a[flip] = a[flip, ::-1]
        logits = net(torch.from_numpy(a).to(device))
        target = torch.from_numpy(labels).to(device)
        loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        loss = (loss * torch.tensor([1.3, 1.0, 0.65, 0.65], device=device)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        if k in (379, 529):
            opt.param_groups[0]["lr"] *= 0.4
        if (k + 1) % 100 == 0:
            print(k + 1, round(float(loss.detach().cpu()), 4), flush=True)
    path = data.OUT / "joined-strips.npz"
    np.savez_compressed(path, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})
    old.corpus.save(
        data.OUT / "strips.json",
        dict(
            weights=data.sha(path),
            pairs=len(rows),
            candidates=len(y),
            positive=len(pos),
            steps=steps,
            seed=85334,
        ),
    )


if __name__ == "__main__":
    fit()
