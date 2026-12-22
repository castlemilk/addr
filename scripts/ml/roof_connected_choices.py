"""Unify connected candidates and measure their geometric and photographic support."""

import cv2
import numpy as np

from . import roof_connected_eaves as m
from . import roof_connected_fit as fit
from .roof_extent_repairs import parts


def geometric(p, meta, prior):
    if len(p.interiors):
        return p
    r, mat, _ = meta
    a = fit.smooth(prior)
    z = a * 0
    q = fit.fit(a, z, [z, z], 0.17, 14.0)
    if not fit.ok(r, q):
        return p
    return m.warp(q, cv2.invertAffineTransform(mat))


def structural(p, g):
    a = p.simplify(0.045 / g)
    angle, w = m.axis(a)
    v = np.diff(np.array(a.exterior.coords), axis=0) * g
    d = (v[:, 0] + 1j * v[:, 1]) * np.exp(-1j * angle)
    err = np.abs(np.angle(np.exp(4j * np.angle(d)))) / 4
    return [
        p.area * g * g,
        p.length * g,
        len(d),
        w,
        p.area / p.convex_hull.area,
        (np.abs(d) * (err > 0.12)).sum(),
        err.max(),
        np.min(abs(d)),
        np.sum(abs(d) < 0.70),
        np.sum(err > 0.13),
        np.sum((err > 0.13) & (abs(d) > 1.2)),
    ]


def examine(shape, p, r, g):
    if not fit.ok(p, shape):
        return p
    # A true area outside the frame has to be judged on the wider view first.
    if r is not None and ((shape - p) - r).area * g * g > 0.02:
        return p
    return shape


def useful_patch(p, q, g):
    # Transfer the complete connected change including both ends, keeping unrelated eaves exact.
    delta = p.symmetric_difference(q)
    joined = delta.buffer(0.28 / g, quad_segs=1, join_style="mitre")
    regions = sorted(parts(joined), key=lambda a: -a.area)
    for area in regions[:2]:
        subset = area & delta
        if subset.area * g * g < 0.6:
            continue
        q1 = (p - area).union(area & q)
        if fit.ok(p, q1) and len(q1.interiors) == len(p.interiors):
            return q1.simplify(0.002)
    return p


def evidence(p, r, meta, field, prior, g):
    _, mat, _ = meta
    a = m.warp(p, mat)
    mask = m.mask(a, prior.shape).astype(bool)
    contour = np.zeros_like(prior)
    cv2.polylines(contour, [np.rint(a.exterior.coords).astype("i")], True, 1, 2)
    seam = contour > 0
    inside = mask & ~prior.astype(bool)
    outside = (prior > 0) & ~mask
    values = []
    for z in [mask, seam, inside, outside]:
        pix = field[z]
        values.extend([float(z.sum()) / max(float(prior.sum()), 1.0)])
        if len(pix):
            values.extend(pix.mean(0))
            values.extend(
                [
                    (pix[:, 0] > 0.7).mean(),
                    (pix[:, 0] < 0.3).mean(),
                    (pix[:, 0] - pix[:, 1] > 0.4).mean(),
                ]
            )
        else:
            values.extend([0.0] * 9)
    values.extend(
        [(p - r).area * g * g, (r - p).area * g * g, p.area / r.area, p.hausdorff_distance(r) * g]
    )
    return values


def candidates(job):
    observation, (photo, prior), meta, field = job
    p = observation["p"]
    g = observation["g"]
    shapes, info, top = fit.new_shapes(p, photo, prior, meta, field, g)
    geom = geometric(p, meta, prior)
    alternatives = dict(
        geometry=geom,
        native=shapes["native"],
        joint=shapes["joint"],
        registered=shapes["registered"],
        patch=useful_patch(p, shapes["joint"], g),
    )
    raw = np.r_[
        structural(p, g),
        info["axes"][2:],
        np.linalg.norm(info["offset"]) * g,
        info["correlation"],
        info["resolution"],
        evidence(p, p, meta, field, prior, g),
    ]
    options = []
    for j, (name, s) in enumerate(alternatives.items()):
        q = examine(s, p, observation.get("frame"), g)
        if p.symmetric_difference(q).area * g * g < 0.01:
            continue
        if any(
            ((q - p) & other).area * g * g > 0.01 for other in observation.get("neighbours", [])
        ):
            continue
        vec = np.r_[
            raw,
            np.eye(len(alternatives))[j],
            structural(q, g),
            evidence(q, p, meta, field, prior, g),
        ]
        options.append((name, q, vec))
    return dict(
        code=observation["code"],
        kind=observation["kind"],
        g=g,
        p=p,
        photo=observation["photo"],
        options=options,
        info=info,
        highest=top,
    )
