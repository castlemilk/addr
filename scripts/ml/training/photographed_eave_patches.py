"""Learn whether visible roof planes continue across a tree, using oriented native RGB crops."""

from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class EndClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 16, 5, stride=2, padding=2),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 40, 3, stride=2, padding=1),
            nn.GroupNorm(5, 40),
            nn.SiLU(),
            nn.AvgPool2d((3, 2), stride=1),
            nn.Flatten(),
            nn.Linear(640, 64),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.encoder(x)


def fit(photos, labels, groups, weights, path):
    """One head judges continuation and a second learns real ridges versus flat-roof seams."""
    torch.manual_seed(40582)
    torch.set_num_threads(3)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    rng = np.random.default_rng(34019)
    a = torch.from_numpy(np.stack(photos)).to(device)
    y = torch.tensor(labels, dtype=torch.float32, device=device)
    ridge = torch.tensor([g != "false-crease" for g in groups], dtype=torch.float32, device=device)
    known = torch.tensor([g != "natural" for g in groups], dtype=torch.float32, device=device)
    w = torch.tensor(weights, dtype=torch.float32, device=device)
    model = EndClassifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.02)
    epochs = 22
    for epoch in range(epochs):
        model.train()
        for ix in np.array_split(rng.permutation(len(y)), max(1, int(np.ceil(len(y) / 96)))):
            ids = torch.from_numpy(ix).to(device)
            x = a[ids].float() / 255.0
            if rng.random() < 0.5:
                x = x.flip(-1)
            if rng.random() < 0.75:
                x[:, :3] = (
                    x[:, :3] * float(rng.uniform(0.86, 1.12)) + float(rng.uniform(-0.045, 0.045))
                ).clamp(0, 1)
            out = model(x)
            stop = F.binary_cross_entropy_with_logits(out[:, 0], y[ids], reduction="none")
            crest = F.binary_cross_entropy_with_logits(out[:, 1], ridge[ids], reduction="none")
            class_weight = 1.0 + 1.8 * (1.0 - ridge[ids])
            loss = ((stop + 0.30 * crest * known[ids] * class_weight) * w[ids]).sum() / w[ids].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in (12, 17):
            for params in opt.param_groups:
                params["lr"] *= 0.38
    model.eval().cpu()
    np.savez_compressed(path, **{k: v.detach().numpy() for k, v in model.state_dict().items()})
    return dict(
        epochs=epochs,
        crops=len(y),
        trainDevice=device,
        parameters=sum(p.numel() for p in model.parameters()),
    )


@lru_cache(maxsize=1)
def load(path, digest):
    from .train_vicmap_junction_folds import sha

    if sha(path) != digest:
        raise ValueError("Changed crop classifier")
    torch.set_num_threads(1)
    model = EndClassifier().eval()
    with np.load(path, allow_pickle=False) as f:
        model.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    return model


def scores(photos, path, digest):
    model = load(path, digest)
    result = []
    with torch.inference_mode():
        for i in range(0, len(photos), 128):
            x = torch.from_numpy(np.stack(photos[i : i + 128])).float() / 255.0
            logits = (model(x) + model(x.flip(-1))) * 0.5
            result.extend(torch.sigmoid(logits).numpy())
    return np.asarray(result)
