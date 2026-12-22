"""Resolve exterior and primary-roof corners and re-entrant eaves on local aerials."""

import torch
from torch import nn
from torch.nn import functional as F

from . import roof_connected_eaves as core


def network(parent=None):
    model = core.contour_net() if parent is None else parent.cpu()
    old = model.end[-1]
    model.end[-1] = head = nn.Conv2d(16, 8, 1)
    if parent is not None:
        with torch.no_grad():
            head.weight[:4].copy_(old.weight)
            head.bias[:4].copy_(old.bias)
            for i in range(4):
                head.weight[4 + i].copy_(old.weight[2 + i // 2] * 0.4)
                head.bias[4 + i] = -3.0
    return model


def loss(z, y):
    # First two fields are masks, next two are their eaves. Then two pairs of corner maps.
    planes = core.objective(z[:, :4], y[:, :2])
    dots = y[:, 2:]
    logits = z[:, 4:]
    bce = F.binary_cross_entropy_with_logits(logits, dots, reduction="none")
    # Use stronger weights on the less common returns, on both surfaces.
    w = torch.tensor([42.0, 68.0, 42.0, 68.0], device=z.device).view(1, -1, 1, 1)
    corners = (bce * (1 + w * dots)).mean()
    incidence = F.max_pool2d(dots.amax(1, keepdim=True), 7, 1, 3)
    local = F.binary_cross_entropy_with_logits(z[:, :2], y[:, :2], reduction="none")
    return planes + 0.73 * corners + 1.8 * (local * incidence).mean()
