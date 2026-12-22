"""Measure both the existing drawing and alternative valleys on the same native roof."""

from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import Polygon

from . import direct_valley_inference as direct
from . import fold_retrace as rgb
from . import valley_branches as branch
from .direct_valleys import roof_chip

CNN_FEATURES = (
    "centre",
    "shaft",
    "weak_shaft",
    "direction",
    "weak_direction",
    "tips",
    "stronger_tip",
    "shaft_above_flanks",
    "direction_at_weaker_end",
)
EXTRA_FEATURES = (
    "branch_probability",
    *CNN_FEATURES,
    "native_seam",
    "incumbent",
    "incumbent_score",
)


@dataclass
class ValleyPool:
    points: np.ndarray
    features: np.ndarray
    # The first entries reproduce the exact current lines, including distinct axes in review.
    existing: dict


def axis_key(row):
    return row["id"], tuple(np.asarray(row["points"]).flatten())


def field_features(points, heat, origin, step, g):
    xy = ((points - origin) / step - 0.5) / 2
    _, u, n = rgb._directions(xy)
    t = np.linspace(0.12, 0.88, 9)[None, :, None]
    at = xy[:, :1] + t * (xy[:, 1:] - xy[:, :1])
    shaft = direct.sample(heat[1], at)
    u1, u2 = u.T
    orientation = (
        direct.sample(heat[3], at) * (u1**2 - u2**2)[:, None]
        + direct.sample(heat[4], at) * (2 * u1 * u2)[:, None]
    )
    tips = direct.sample(heat[2], xy)
    flank = n[:, None, :] * 0.65 / (g * 2 * step)
    background = (direct.sample(heat[1], at - flank) + direct.sample(heat[1], at + flank)) / 2
    return (
        direct.sample(heat[0], at[:, 2:-2]).max(1),
        shaft.mean(1),
        np.quantile(shaft, 0.2, axis=1),
        orientation.mean(1),
        np.quantile(orientation, 0.2, axis=1),
        tips.mean(1),
        tips.max(1),
        (shaft - background).mean(1),
        np.minimum(orientation[:, :3].mean(1), orientation[:, -3:].mean(1)),
    )


def measure(photo, roof, g, drawing):
    if (
        not isinstance(roof, Polygon)
        or not roof.is_valid
        or roof.is_empty
        or not 0.04 <= g <= 0.32
        or not 35 <= roof.area * g**2 <= 1600
    ):
        return None
    origin = np.floor(roof.bounds[:2]).astype(int) - 3
    high = np.ceil(roof.bounds[2:]).astype(int) + 4
    if np.any(origin < 0) or np.any(high > photo.size):
        return None
    gray = np.asarray(photo.crop((*origin, *high)).convert("L"))
    raw = branch._optical(gray, origin, roof, g)
    if not len(raw):
        return None
    simple, corners, rays, convex = branch._outline(roof, g)
    skeleton = branch._skeleton(simple, origin, g)
    joins = branch._junctions(raw, g)
    points, sources = branch._hypotheses(raw, skeleton, joins, corners, rays, [], g)
    native, _ = rgb.extract(photo, roof, g)
    # Include a measured end at the eave as a competing axis. An extension must
    # intersect the first boundary along the same line and stay on this component.
    receivers = direct.receivers(roof, g)
    extended = []
    for p in native:
        b = direct.bound_line(p, roof, g, receivers)
        if b is not None and np.linalg.norm(b - p, axis=1).max() * g > 0.12:
            extended.append(b)
    seams = np.concatenate((native, np.asarray(extended).reshape(-1, 2, 2)))
    linked = branch._linked(gray, origin, roof, raw, joins, skeleton, g)
    points, sources = branch._unique(
        np.concatenate((seams, points, linked)),
        np.r_[np.full(len(seams), 7, int), sources, np.full(len(linked), 6, int)],
        g,
    )
    length = np.linalg.norm(points[:, 1] - points[:, 0], axis=1) * g
    ok = (length >= max(0.85, 4 * g)) & shapely.covers(
        roof.buffer(1e-6), shapely.linestrings(points)
    )
    points, sources = points[ok], sources[ok]
    prior = {}
    for layer in (drawing, drawing["reviewCrests"]):
        for r in layer["lines"]:
            if r["kind"] == "valley":
                prior[axis_key(r)] = r
    old = np.asarray([r["points"] for r in prior.values()]).reshape(-1, 2, 2)
    points = np.concatenate((old, points))
    if not len(points):
        return None
    sources = np.r_[np.full(len(old), 5, int), sources]
    x = branch._features(
        gray,
        origin,
        roof,
        points,
        np.where(sources == 7, 0, sources),
        (raw, skeleton, joins, corners, rays, convex),
        g,
    )
    chip, offset, step = roof_chip(photo, roof, g)
    heat = direct.fields(chip, direct.deployed()[0])
    native_score = np.r_[
        [r.get("score", 0.0) for r in prior.values()], np.zeros(len(points) - len(old))
    ]
    features = np.column_stack(
        (
            x,
            branch.probabilities(x, branch.checkpoint()[0]),
            *field_features(points, heat, offset, step, g),
            sources == 7,
            sources == 5,
            native_score,
        )
    ).astype(np.float32)
    return ValleyPool(points, features, {k: i for i, k in enumerate(prior)})
