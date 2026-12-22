"""Identify contained ridge strokes whose supported span already belongs to a longer crest."""

import json
from functools import lru_cache

import numpy as np

from . import ridge_continuation as base


def proposals(frame, lines):
    axes = base.paths(lines, frame.g)
    if len(axes) < 2:
        return
    optical = {}
    for drop, p in axes.items():
        for keep, q in axes.items():
            if keep == drop:
                continue
            size = np.linalg.norm(p[1] - p[0])
            length = np.linalg.norm(q[1] - q[0])
            if length < size + 0.24:
                continue
            u = base.unit(q[1] - q[0])
            n = base.geom.normal(u)
            share, off, cos = base.core.parent.whole.overlap(q, p)
            stations = np.sort((p - q[0]) @ u)
            if (
                share < 0.78
                or cos < 0.981
                or off > 0.9
                or min(stations[0], length - stations[1]) < -0.42
            ):
                continue
            for i in (keep, drop):
                if i not in optical:
                    optical[i] = base.optical(frame, axes[i])
            station_points = q[0] + ((p - q[0]) @ u)[:, None] * u
            opposite = np.linalg.norm(p - station_points, axis=1)
            # If the weaker stroke carried a distinct tile-cap response across
            # the shared span, it can be a second parallel ridge on a stepped roof.
            a = optical[drop]
            b = base.optical(frame, station_points)
            x = np.r_[
                share,
                off,
                cos,
                size,
                length,
                stations[0],
                length - stations[1],
                np.sort(opposite),
                abs((p - q[0]) @ n).mean(),
                frame.g,
                frame.roof.area,
                lines[keep].get("score", 0.5),
                lines[drop].get("score", 0.5),
                a,
                b,
                a - b,
                optical[keep][:9],
            ]
            yield keep, drop, q, x


@lru_cache(maxsize=1)
def policy():
    c = json.loads((base.OUT / "contained-selection.json").read_bytes())
    path = base.OUT / "contained.npz"
    if base.core.parent.whole.sha(path) != c["weights"]:
        raise ValueError("Contained crest weights changed")
    with np.load(path, allow_pickle=False) as w:
        return dict(w), c["cut"]
