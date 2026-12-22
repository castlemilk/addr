"""Local extension geometry. All positions including the eave are in ground metres."""

import numpy as np
import shapely

from . import roof_junction_geometry as geom
from .intersecting_pitch_evidence import cross, units

norm = np.linalg.norm


def notches(ctx):
    d = units(ctx.sides)
    p = np.roll(d, 1, axis=0)
    i = np.flatnonzero(cross(p, d) < -0.52)
    return ctx.ring[i], units(p[i] - d[i])


def notch_paths(ctx):
    """Ask where the two edges of an extension meet the through ridge."""
    start, ray = notches(ctx)
    if not len(start):
        return np.empty((0, 2, 2))
    o = geom.centres(ctx)
    paths = []
    for p, d in zip(start, ray, strict=True):
        # Each adjacent eave can define a different half-width. Use the
        # width across the wing, never the length of a distant side extension.
        forward = ctx.axes[ctx.axes @ d > 0.25]
        if len(forward) != 2:
            continue
        a, b = forward
        q = (ctx.ring - p) @ forward.T
        marks = [o]
        for j in range(2):
            width = q[(q[:, j] > 2.0) & (q[:, j] < 19.0), j]
            for half in np.unique(np.round(width / 2, 2))[:6]:
                marks.append(p + half * (a + b)[None])
        # Also intersect the diagonal with a crease observed on the roof.
        u = units(ctx.segments[:, 1] - ctx.segments[:, 0])
        den = cross(d, u)
        dist = cross(ctx.segments[:, 0] - p, u) / np.where(abs(den) > 0.4, den, 1)
        tip = p + dist[:, None] * d
        near = norm(ctx.segments - tip[:, None], axis=2).min(1)
        marks.append(tip[(abs(den) > 0.4) & (near < 0.87)])
        tip = np.concatenate(marks)
        diff = tip - p
        size = norm(diff, axis=1)
        keep = (
            (size > 1.28)
            & (size < 14)
            & (units(diff) @ d > 0.90)
            & shapely.contains_xy(ctx.shape.buffer(-0.36), *tip.T)
        )
        if keep.any():
            paths.extend(np.stack([tip[keep], np.broadcast_to(p, tip[keep].shape)], 1))
    if not paths:
        return np.empty((0, 2, 2))
    p = geom.image.compact(np.array(paths), 0.16)
    return p[shapely.covers(ctx.shape.buffer(0.002), shapely.linestrings(p))]


def profile(ctx, paths):
    """A diagonal must separate two planes. Test the neighbouring ridge,
    continuation, opposing side of a wing and the support at each end."""
    a, b = paths.transpose(1, 0, 2)
    length = norm(b - a, axis=1)
    u = units(b - a)
    d = abs(u @ ctx.axes[:2].T)
    x = geom.image.branch_features(ctx, paths)
    if x is None:
        return
    diag = geom.support(ctx, a, b)
    contrast = geom.strips(ctx, a, b)
    rev = geom.support(ctx, a, a - (b - a) * 0.84)
    ahead = geom.support(ctx, b, b + u * np.minimum(2.5, length * 0.65)[:, None])
    ring, ray = notches(ctx)
    contact = []
    for tip, v in [(a, u), (b, -u)]:
        gap = norm(tip[:, None] - ring, axis=2)
        edge = shapely.distance(ctx.shape.exterior, shapely.points(tip))
        contact.append(
            np.column_stack(
                [
                    gap.min(1, initial=8),
                    np.max((ray @ v.T).T * np.exp(-gap / 0.38), 1, initial=0.0),
                    edge,
                ]
            )
        )
    # Orientations of both gable families flanking the proposed valley.
    axes = ctx.axes[:2][None] * np.sign(u @ ctx.axes[:2].T)[:, :, None]
    tip = np.repeat(a, 2, axis=0)
    v = axes.reshape(-1, 2)
    t = np.repeat(np.minimum(length, 4), 2)[:, None]
    inward = geom.support(ctx, tip, tip + v * t)[:, 0].reshape(-1, 2)
    far = geom.support(ctx, tip, tip - v * t)[:, 0].reshape(-1, 2)
    sibling = 2 * (u[:, None] * axes).sum(2, keepdims=True) * axes - u[:, None]
    outlet = tip + np.repeat(length, 2)[:, None] * sibling.reshape(-1, 2)
    side = geom.support(ctx, tip, outlet)[:, 0].reshape(-1, 2)
    mate = norm(outlet[:, None] - ring, axis=2).min(1, initial=8).reshape(-1, 2)
    wing = np.stack([inward, far, side, mate, inward * side, np.maximum(inward, far) * side], 2)
    strength = np.column_stack(
        [d.min(1), diag, contrast, rev, ahead, wing.min(1), wing.max(1), *contact]
    )
    return np.column_stack([strength, x]).astype("f4")


def canonical(paths):
    p = paths.copy()
    # Stable direction for the optical features across all sources.
    flip = (p[:, 1] - p[:, 0]) @ np.array([1.0, 0.33]) < 0
    p[flip] = p[flip, ::-1]
    return p


def pool(ctx):
    """Training and inference use the same real image and eave proposals."""
    p = notch_paths(ctx)
    _, s = geom.image.candidates(ctx)
    if len(s):
        # Include the most substantial raw optical lines as hard negatives.
        order = np.argsort(-norm(s[:, 1] - s[:, 0], axis=1), kind="stable")[:55]
        p = np.concatenate([p, s[order]])
    return canonical(p)
