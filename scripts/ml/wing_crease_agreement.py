"""Cross-check a learned junction fit against the continuous colour edge on both pitched faces."""

import numpy as np

from .intersecting_pitch_evidence import units


def optical_score(x):
    centred = 0.29 * x[:, 0] + 0.28 * x[:, 1] + 0.12 * x[:, 3] + 0.21 * x[:, 4] + 0.10 * x[:, 7]
    return centred + 0.22 * x[:, 20]


def evidence(paths, x, scores):
    learned = int(np.argmax(scores))
    optical = optical_score(x)
    edge = int(np.argmax(optical))
    a, b = paths[learned], paths[edge]
    angle = np.degrees(np.arccos(abs(units(a[1] - a[0]) @ units(b[1] - b[0])).clip(0, 1)))
    gap = np.minimum(np.linalg.norm(a - b, axis=1).max(), np.linalg.norm(a - b[::-1], axis=1).max())
    return (
        learned,
        edge,
        float(angle),
        float(gap),
        float(min(optical[learned], optical[edge]) - optical[0]),
    )


def decide(e, scores, base, policy):
    learned, edge, angle, gap, gain = e
    if scores[learned] >= base:
        return learned
    if (
        policy
        and learned
        and edge
        and scores[learned] > 0
        and angle <= policy["degrees"]
        and gap <= policy["metres"]
        and gain >= policy["contrast"]
    ):
        return edge if policy["use"] == "colour edge" else learned
    return 0
