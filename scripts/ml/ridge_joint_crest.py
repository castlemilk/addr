"""Choose one physical crest when a proposed endpoint and a second stroke describe the same span."""

import json
from functools import lru_cache

import numpy as np
from shapely.geometry import LineString

from . import ridge_continuation as base


def candidates(frame, lines, tips):
    axes = base.paths(lines, frame.g)
    photos = {}

    def profile(i):
        if i not in photos:
            photos[i] = base.optical(frame, axes[i])[:9]
        return photos[i]

    # A local endpoint is evidence for a common span. It does not have to pass
    # the single-line extension gate to be tested together with the other stroke.
    for slot, end, tip, x in tips:
        a = axes[slot]
        origin = a[1 - end]
        new = np.stack([origin, tip])
        length = np.linalg.norm(tip - origin)
        u = base.unit(tip - origin)
        n = base.geom.normal(u)
        for other, p in axes.items():
            if other == slot:
                continue
            share, off, cos = base.core.parent.whole.overlap(new, p)
            if share < 0.52 or off > 1.05 or cos < 0.985:
                continue
            t = (p - origin) @ u
            if t[1] < t[0]:
                p = p[::-1]
                t = t[::-1]
            # Only consider a partner that accounts for part of the missing span,
            # or is contained in the proposed full crest. An open gap needs roof pixels.
            if t[0] < -1.0 or t[1] > length + 1.0:
                continue
            near_tip = np.linalg.norm(p[1] - tip)
            old_station = (a[end] - origin) @ u
            extended = min(length, t[1]) - max(old_station, t[0])
            if extended < 0.13 and near_tip > 1.25:
                continue
            enddiff = (p[1] - tip) @ n
            overlap0, _, _ = base.core.parent.whole.overlap(a, p)
            target = new[::-1] if end == 0 else new
            if not frame.roof.buffer(0.22).covers(LineString(target)):
                continue
            feats = np.r_[
                x,
                share,
                off,
                cos,
                near_tip,
                abs(enddiff),
                t[0],
                length - t[1],
                extended,
                overlap0,
                length,
                np.linalg.norm(p[1] - p[0]),
                lines[slot].get("score", 0.5),
                lines[other].get("score", 0.5),
                profile(slot),
                profile(other),
            ]
            yield slot, other, target, feats, end


@lru_cache(maxsize=1)
def weights():
    models = {}
    settings = json.loads((base.OUT / "joint-selection.json").read_bytes())
    for kind, rule in settings["heads"].items():
        path = base.OUT / ("physical-" + kind + ".npz")
        if base.core.parent.whole.sha(path) != rule["weights"]:
            raise ValueError("Physical crest weights differ")
        with np.load(path, allow_pickle=False) as w:
            models[kind] = (dict(w), rule["cut"])
    return models
