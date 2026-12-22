"""Candidate context, measured identically before training and during review."""

import numpy as np

from .roof_cover_appearance import describe, frames


def features(rgb, g, bank, indices, x):
    if not len(indices):
        return np.empty((0, 0), "f4")
    q = [bank[j] for j in indices]
    boxes = frames([r["ring"] for r in q])
    appearance = describe(rgb, boxes, g)
    # A patio can have two short returns halfway down the same wall.
    # Agreement from different detectors is more useful than duplicate votes.
    starts = np.array([r["ring"][0] for r in q])
    ends = np.array([r["ring"][-1] for r in q])
    anchors = np.array([r["edge"] for r in q])
    method = np.array([r["source"] for r in q])
    diff = (
        np.abs(x[:, None, 74] - x[None, :, 74])
        + np.linalg.norm(starts[:, None] - starts[None, :], axis=2) * g
        + np.linalg.norm(ends[:, None] - ends[None, :], axis=2) * g
    )
    alt = (anchors[:, None] == anchors[None, :]) & (method[:, None] != method[None, :])
    near = np.where(alt, diff, 20).min(1).clip(0, 20)
    same = anchors[:, None] == anchors[None, :]
    # Strong sections on another wall are a cue for a possible second cover.
    contrast = x[:, 2] * x[:, 17] * x[:, 47] * x[:, 64] * (1 - x[:, 65])
    opposite = np.where(~same, contrast[None, :], 0).max(1)
    widths = x[:, 72] / np.maximum(0.1, x[:, 74])
    return np.column_stack(
        [
            x,
            appearance,
            near,
            opposite,
            widths,
            method == "colour",
            method == "laser",
            method == "step",
            np.minimum(x[:, 15], x[:, 30]),
            np.maximum(x[:, 15], x[:, 30]),
            np.minimum(x[:, 17], x[:, 47]),
            np.max(x[:, [17, 47]], axis=1),
            x[:, 66] - x[:, 67],
            x[:, 64] * (1 - x[:, 65]),
            x[:, 15] * x[:, 2],
            x[:, 184] + x[:, 185],
            x[:, 184] < 0.4,
            x[:, 185] < 0.4,
        ]
    ).astype("f4")
