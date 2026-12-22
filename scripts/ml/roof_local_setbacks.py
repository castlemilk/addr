"""Match the endpoints of each change of depth on both the primary and the full surface."""

import cv2
import numpy as np

from . import roof_connected_fit as fit
from . import roof_connected_material as material


def linked(cost, convex, inside, penalty):
    """Prefix and suffix minima select a previous depth on the correct side of the step.
    A step down starts on an outer corner and ends on a setback. Reverse on a step up.
    """
    n, w = cost.shape
    rows = np.arange(n)
    back = np.empty((w, n), np.int32)
    total = cost[:, 0].copy()
    for k in range(1, w):
        best = total.copy()
        parent = rows.copy()
        for order, start, end in ((rows, convex, inside), (rows[::-1], inside, convex)):
            score = (total - penalty * 0.4 * start[:, k - 1])[order]
            minima = np.minimum.accumulate(score)
            idx = np.maximum.accumulate(np.where(score == minima, rows, 0))
            dest = order[1:]
            trial = minima[:-1] + penalty * (1 - 0.4 * end[dest, k])
            use = trial < best[dest]
            best[dest[use]] = trial[use]
            parent[dest[use]] = order[idx[:-1][use]]
        total = best + cost[:, k]
        back[k] = parent
    trace = np.empty(w, np.int32)
    trace[-1] = np.argmin(total)
    for k in range(w - 1, 0, -1):
        trace[k - 1] = back[k, trace[k]]
    return trace


def surface(prob, edge, tips, grad, unit, penalty):
    body = np.ones(prob.shape, bool)
    high, low = [cv2.dilate(np.ascontiguousarray(a), np.ones((3, 3), np.uint8)) for a in tips]
    for rot in range(4):
        a, b, h, j, dy = [np.rot90(v, rot) for v in (prob, edge, high, low, grad[rot % 2])]
        y = np.arange(len(a))[:, None]
        yes = a > 0.47
        ok = yes.sum(0) >= 3
        center = 0.5 * (yes.argmax(0) + len(a) - 1 - yes[::-1].argmax(0))
        cue = 2 * a - 1
        normal = cv2.blur(np.ascontiguousarray(dy), (7, 1))
        score = np.cumsum(cue, axis=0) - cue - 1.45 * b - 2.4 * normal
        score += 1.35 * np.maximum(0, y - center)
        score[:, ~ok] = 0
        depth = linked(score, h, j, penalty * np.clip(0.18 / unit, 0.65, 1.6))
        body &= np.rot90((y >= depth) & ok[None, :], -rot)
    return material.tidy(fit.vector(body), unit)


def candidates(p, g, d):
    a = d["matrix"]
    inv = cv2.invertAffineTransform(a)
    unit = g / np.linalg.norm(a[0, :2])
    r = fit.m.warp(p, a)
    full, main, edge, seam, c, s, h, t, dev, _ = np.moveaxis(d["field"], -1, 0)
    prior = d["prior"]
    grad = fit.gradients(d["image"])
    color, _ = material.likelihood(d["image"], prior)
    old = fit.smooth(prior)
    weak = np.clip(0.085 + dev, 0.085, 0.34)
    blend = (0.88 - weak) * full + weak * old + 0.12 * color
    q = surface(blend, edge, (c, s), grad, unit, 10.0)
    primary = surface(np.minimum(full, main), seam, (h, t), grad, unit, 11.0)
    if not fit.ok(r, q) or p.interiors:
        q = r
    if primary is None or primary.area < 0.27 * r.area:
        primary = q
    coarse, _, _ = material.matte(d["image"], prior, unit)
    if not fit.ok(r, coarse):
        coarse = r
    native = fit.fit(0.90 * full + 0.10 * old, edge, grad, unit, 8.0)
    if not fit.ok(r, native):
        native = r

    def back(z):
        return p if z is r else fit.m.warp(z, inv)

    return dict(learned=back(q), primary=back(primary), colour=back(coarse), mask=back(native))
