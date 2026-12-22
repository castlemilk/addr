"""Per-station fusion of RGB and SAM logits for both ends of a straight eave."""

import torch
from torch import nn

from . import eave_pairs as pairs


class Fusion(nn.Module):
    def __init__(self, colour, joint):
        super().__init__()
        self.colour = colour.requires_grad_(False)
        self.joint = joint.requires_grad_(False)
        # Compare local peaks, contrasts and disagreement, with context along and across the edge.
        self.head = nn.Sequential(
            nn.Conv2d(15, 18, (3, 5), padding=(1, 2)),
            nn.GroupNorm(3, 18),
            nn.SiLU(),
            nn.Conv2d(18, 8, (3, 5), padding=(1, 2)),
            nn.SiLU(),
            nn.Conv2d(8, 3, 1),
        )
        self.head[-1].bias.data.zero_()

    def forward(self, x):
        a = self.colour.layers(x[:, :10])
        b = self.joint.layers(x)
        z = x[:, :10, :, pairs.PAD : -pairs.PAD]
        rel = torch.cat((a, b, (a - b).abs(), a - a.amax(-1, True), b - b.amax(-1, True), z), 1)
        gate, correction, trust = self.head(rel).chunk(3, 1)
        # No corner may disconnect from its neighbour. Integrate over the entire straight span.
        score = torch.lerp(a, b, gate.sigmoid()) * (0.5 + trust.sigmoid()) + 1.5 * correction.tanh()
        score = score.flatten(1)
        interp = torch.lerp(
            score.index_select(1, self.joint.left),
            score.index_select(1, self.joint.right),
            self.joint.amount,
        )
        return interp.reshape(len(x), pairs.N, 49, 49).sum(1) / pairs.N**0.5
