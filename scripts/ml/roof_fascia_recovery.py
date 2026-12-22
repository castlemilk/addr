"""Assemble corroborated through-ridges and shorter gable caps on a crestless multi-wing roof."""

import numpy as np


def supported(graph, x, kinds, learned, g, cutoff):
    """Use the measured cap, two incident planes and other wing solutions jointly."""
    x = np.asarray(x)
    length = x[:, -2]
    consensus = x[:, -1]
    optical = np.clip(5 * (x[:, 49] + x[:, 53]), 0, 1)
    span = np.clip((length - 0.6) / 4, 0, 1)
    previous_valley = np.maximum(x[:, 62], x[:, 65])
    scores = learned.copy()
    ridge = kinds == 0
    scores[ridge] = 0.27 * learned[ridge] + span[ridge] * (
        0.32 * consensus[ridge] + 0.41 * optical[ridge]
    )
    hip = kinds == 1
    scores[hip] = 0.35 * learned[hip] + span[hip] * (0.30 * consensus[hip] + 0.35 * optical[hip])
    valley = kinds == 2
    scores[valley] = 0.22 * learned[valley] + span[valley] * (
        0.22 * consensus[valley] + 0.34 * optical[valley] + 0.22 * previous_valley[valley]
    )
    keep = (scores >= cutoff) & (length >= max(0.6, 3 * g))
    axes = []
    for i, q in enumerate(graph["lines"]):
        if not keep[i] or q["kind"] != "ridge":
            continue
        p = np.asarray(q["points"])
        u = p[1] - p[0]
        axes.append(u / np.linalg.norm(u))
    if len(axes) < 2 or np.abs(np.array(axes) @ np.array(axes).T).min() > 0.55:
        return None
    # A straight through-ridge continues at its height through a crossing.
    # Exposed gable ends and converging hips provide separate summit evidence.
    for i, a in enumerate(graph["apexes"], start=len(graph["lines"])):
        p = np.asarray(a["point"])
        ends = []
        for j, q in enumerate(graph["lines"]):
            if keep[j] and q["kind"] in ("hip", "ridge"):
                line = np.asarray(q["points"])
                d = np.linalg.norm(line - p, axis=1) * g
                if d.min() < 0.035:
                    ends.append((q["kind"], scores[j]))
        terminal = x[i, 31] <= 1 and (x[i, 27] <= 1.4 or x[i, 32] >= 2)
        if not ends or not terminal:
            keep[i] = False
            continue
        support = max(v for _, v in ends)
        scores[i] = 0.18 * learned[i] + 0.32 * support + 0.20 * consensus[i] + 0.30 * optical[i]
        keep[i] = scores[i] >= cutoff
    # Explain a sizeable photograph-supported network, with credit for
    # continuous ridge length and a cost per additional speculative branch.
    contribution = (scores - cutoff) * np.sqrt(np.clip(length, 0, 24))
    merit = (
        contribution[keep & ridge].sum()
        + 0.40 * contribution[keep & valley].sum()
        + 0.15 * scores[keep & (kinds == 3)].sum()
    )
    return float(merit), keep, scores


def choose(opts, probabilities, g, policy, *, simulate=False):
    base = opts[0][1]
    if not simulate and (
        base["apexes"] or any(q["kind"] in ("ridge", "hip") for q in base["lines"])
    ):
        return None
    if not simulate and any(name == "earlier" for name, _, _, _ in opts):
        return None
    best = None
    for i, ((name, graph, x, kinds), p) in enumerate(zip(opts, probabilities, strict=True)):
        if "combined-fascia" not in name:
            continue
        row = supported(graph, x, kinds, p, g, policy["cutoff"])
        if row and row[0] >= policy["minimumSupport"] and (best is None or row[0] > best[0]):
            best = (row[0], i, row[1], row[2])
    return best


def review(opts, probabilities, g):
    """Return one complete, independently ranked drawing for human inspection."""
    trial = choose(opts, probabilities, g, dict(cutoff=0.22, minimumSupport=0.35))
    if trial is None:
        return None
    _, i, _, scores = trial
    _, graph, x, kinds = opts[i]
    x = np.asarray(x)
    keep = (x[:, -2] >= max(0.75, 3 * g)) & (kinds != 3)
    ends = np.asarray(
        [
            p
            for j, q in enumerate(graph["lines"])
            if keep[j] and q["kind"] in ("ridge", "hip")
            for p in q["points"]
        ]
    ).reshape(-1, 2)
    for j, peak in enumerate(graph["apexes"], start=len(graph["lines"])):
        terminal = x[j, 31] <= 1 and (x[j, 27] <= 1.4 or x[j, 32] >= 2)
        keep[j] = (
            terminal
            and len(ends) > 0
            and np.min(np.linalg.norm(ends - peak["point"], axis=1)) * g < 0.035
        )
    return i, keep, scores
