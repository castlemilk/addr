"""Pick an eave proposal or hold it for review. No photo or property identifiers."""

import numpy as np

from .roof_return_fit import tree_predict


def predict(items, weights):
    if not items:
        return []
    x = np.array([item["x"] for item in items], dtype="f4")
    if x.shape[1] != 44 or not np.isfinite(x).all():
        raise ValueError("Bad edge evidence")
    # One batch of rows through all trees, with the frozen estimator's precision.
    return tree_predict(x, weights)


def select(status, candidates, cutoff=None):
    """Keep translations intact. The simple comparator only restores confirmed edges."""
    if status == "offset":
        return "trial", "whole outline"
    valid = []
    for i, c in enumerate(candidates):
        x = c["x"]
        colour, height, peak = x[2:5]
        ends = x[24]
        gain = x[26]
        if c["source"] == "trial":
            # A distant contrasting feature cannot stand in for a weak return.
            if peak > 0.4 and ends < 0.3:
                return "hold", "stronger parallel edge beyond a weak end"
            return "trial", "accepted side"
        if abs(c["move"]) > 0.71 or max(colour, height, peak) > 0.26:
            continue
        if c["source"] == "prior" and ends >= 0.65 and gain > 0.20:
            valid.append((1.0, i, "optical edge supported at both ends"))
        elif cutoff is not None and c["score"] >= cutoff and ends >= 0.32 and gain > 0.12:
            valid.append((c["score"], i, "learned return check"))
    if len({candidates[i]["edge"] for _, i, _ in valid}) > 1:
        return "hold", "competing sides"
    if valid:
        _, index, reason = max(valid)
        return index, reason
    return "trial", "no supported alternative"


def apply(actions, items, cutoff):
    choice, reason = select(actions["review"]["status"], items, cutoff)
    if choice == "trial":
        return actions["review"]
    if choice == "hold":
        return dict(status="review", proposal=None, reason=reason)
    c = items[choice]
    return dict(
        status="edge_fit", proposal=c["proposal"], reason=reason, edge=c["edge"], move=c["move"]
    )
