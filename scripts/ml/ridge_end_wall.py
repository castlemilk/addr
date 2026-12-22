"""Measure whether the projected eave is an actual roof termination in the original wider photo."""

import hashlib
import inspect
import json
from functools import lru_cache

import numpy as np

from . import ridge_stop_choice as core

OUT = core.OUT / "wing"


def features(frame, z):
    k = np.flatnonzero(z.eave & (z.advance > 0.18))
    if not len(k):
        return None
    aligned = k[z.kinds[k] == core.STRUCTURAL_EAVE]
    j = int(aligned[0] if len(aligned) else k[np.argmax(z.advance[k])])
    point = z.points[j]
    edges = frame.edges
    seg = edges[:, 1] - edges[:, 0]
    t = ((point - edges[:, 0]) * seg).sum(1) / np.maximum(0.001, frame.lengths**2)
    near = edges[:, 0] + t.clip(0, 1)[:, None] * seg
    edge = int(np.linalg.norm(near - point, axis=1).argmin())
    n = frame.axes[edge].copy()
    ray = core.parent.geom.normal(n)
    if ray @ z.outward < 0:
        ray = -ray
    p = near[edge]
    ends = (edges[edge] - p) @ n
    ww = np.array([-min(ends), max(ends)]).clip(0.14, 11.0)
    fr = np.r_[np.linspace(-0.86, -0.12, 7), np.linspace(0.12, 0.86, 7)]
    dist = np.array(
        [-1.40, -1.05, -0.80, -0.58, -0.37, -0.18, 0, 0.18, 0.37, 0.58, 0.80, 1.05, 1.40]
    )
    along = fr * np.where(fr < 0, ww[0], ww[1])
    pos = p + along[:, None, None] * n + dist[None, :, None] * ray
    lum = np.log(0.08 + frame.at(frame.light, pos))
    color = frame.colour(pos)
    saturated = (color[:, :, 1:] ** 2).sum(2) ** 0.5
    green = frame.at(frame.crown, pos)
    xy = pos / frame.g
    bounds = np.array(frame.mask.shape[::-1])
    valid = ((xy >= 1) & (xy < bounds - 1)).all(2)
    # Inspect both shoulders. An address or terrace parcel seam can cut across
    # a continuous, textured roof with no wall in the photo.
    inside = np.median(lum[:, 1:5], axis=1)
    outside = np.median(lum[:, 8:12], axis=1)
    broad = np.linalg.norm(
        np.median(color[:, 8:12], axis=1) - np.median(color[:, 1:5], axis=1), axis=1
    )
    center = lum[:, 3:10]
    dip = np.maximum(0.0, np.minimum(inside, outside) - center.min(1))
    edge_band = np.abs(np.diff(lum, axis=1))
    change = np.maximum(abs(inside - outside), dip)
    wall = []
    hand = []
    for side in (slice(0, 7), slice(7, 14)):
        levels = []
        for v in (
            inside - outside,
            abs(inside - outside),
            dip,
            change,
            broad,
            edge_band[:, 3:9].max(1),
            edge_band[:, [0, 1, 10, 11]].mean(1),
            green[:, 7:11].mean(1),
            saturated[:, 8:11].mean(1),
            valid[:, 7:11].mean(1),
        ):
            levels.extend(np.quantile(v[side], [0.20, 0.50, 0.80]))
        avg = np.median(lum[side], axis=0)
        strongest = int(np.argmax(abs(np.diff(avg))[2:10]) + 2)
        interior_scatter = np.median(np.std(lum[side, :5], axis=1))
        shoulder = np.median(change[side])
        levels.extend(
            [strongest, abs(np.diff(avg))[strongest], shoulder / (0.05 + interior_scatter)]
        )
        hand.append(shoulder)
        wall.extend(levels)
    signed = np.median(lum[:7], axis=0) - np.median(lum[7:], axis=0)
    # A plane contrast that survives past the mapped boundary is evidence for an
    # adjoining roof component. Directly measure its colour change and contrast.
    wall.extend(
        [
            min(hand),
            max(hand),
            np.mean(hand),
            np.median(signed[:5]),
            np.median(signed[8:]),
            ww.min(),
            ww.max(),
            abs(ray @ z.outward),
            valid.mean(),
        ]
    )
    return np.asarray(wall, dtype="float32")


def signature():
    return hashlib.sha256(inspect.getsource(features).encode()).hexdigest()


@lru_cache(maxsize=1)
def weights():
    card = json.loads((OUT / "wall.json").read_bytes())
    f = OUT / "wall.npz"
    if card["geometry"] != signature() or core.parent.whole.sha(f) != card["weights"]:
        raise ValueError("Physical eave predictor changed")
    with np.load(f, allow_pickle=False) as arr:
        return dict(arr)


def ratings(x):
    if x is None:
        return None
    # The stronger shoulder can be a parked vehicle, chimney or tree. The
    # weaker shoulder measures a photographically coherent transverse break.
    observed = float(x[-9])
    return dict(
        physical=float(core.prob(weights(), x[None])[0]), contrast=observed, visible=float(x[-1])
    )
