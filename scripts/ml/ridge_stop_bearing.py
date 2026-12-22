"""Finish the crest at the eave while preserving the observed bearing of the existing ridge."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import ridge_stop_choice as core

OUT = core.OUT / "wing"


def along_ray(z, j, g, rule):
    if not j or not z.eave[j]:
        return j
    delta = z.points - z.points[0]
    cross = abs(delta @ core.parent.geom.normal(z.outward))
    step = z.advance[j]
    forward_limit, ratio = rule
    # A sub-tolerance extension supplies little leverage to rotate an entire
    # already observed crest. At longer range allow a proportional bearing change.
    allowance = g if step <= forward_limit else max(g, ratio * step)
    if cross[j] <= allowance:
        return j
    valid = (
        z.eave
        & (cross <= max(0.065, 0.65 * g))
        & (z.advance > 0.18)
        & (abs(z.advance - step) < max(0.24, 2 * g))
    )
    if not valid.any():
        return 0
    return int(np.argmin(np.where(valid, cross + 0.10 * abs(z.advance - step), np.inf)))


@lru_cache(maxsize=1)
def rule():
    c = json.loads((OUT / "bearing.json").read_bytes())
    if c["parent"] != core.parent.whole.sha(OUT / "owner-choice.json") or c[
        "engine"
    ] != core.parent.whole.sha(Path(__file__)):
        raise ValueError("Crest-bearing calibration changed")
    return c["rule"]
