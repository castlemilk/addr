"""Photo-only lower roof student. Elevations appear only in the loss used during fitting."""

import numpy as np
import torch
from torch import nn


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        stem = []
        a = 3
        for b in [16, 32, 48]:
            stem.extend(
                [
                    nn.Conv2d(a, b, 3, 2, 1, bias=False),
                    nn.BatchNorm2d(b),
                    nn.SiLU(),
                    nn.Conv2d(b, b, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(b),
                    nn.SiLU(),
                ]
            )
            a = b
        self.stem = nn.Sequential(*stem)
        self.grid = nn.Sequential(nn.Conv2d(a, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 1, 1))
        self.codes = nn.Sequential(
            nn.Conv2d(a, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64 * 16, 64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 13),
        )

    def forward(self, x):
        c = x.to(torch.float32).permute(0, 3, 1, 2) / 255
        channels = torch.stack(
            [(c.mean(1) - 0.42) * 3.5, (c[:, 0] - c[:, 1]) * 7, (c[:, 2] - c[:, 1]) * 7], dim=1
        )
        z = self.stem(channels)
        return self.codes(z), self.grid(z).squeeze(1)


def restore(path, device="cpu"):
    net = Student()
    with np.load(path, allow_pickle=False) as f:
        net.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in f.items()})
    return net.to(device).eval()


@torch.inference_mode()
def predict(net, rgb):
    z = torch.as_tensor(np.ascontiguousarray(rgb), device=next(net.parameters()).device)
    y, h = net(z)
    a, b = net(z.flip(2))
    return (
        torch.cat([((y + a) * 0.5).sigmoid(), ((h + b.flip(2)) * 0.5).flatten(1)], dim=1)
        .cpu()
        .numpy()
    )
