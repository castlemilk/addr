"""Fit crossing roof planes from the eaves and native colour photo, in metres.

The two main pitch families share a crest height at the crossing. With equal
pitch within each family, all four seams have the same absolute slope in the
eave frame. Vary that ratio for the whole roof, never per diagonal.
"""

import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon

from . import roof_branch_candidates as image
from .intersecting_pitch_evidence import cross, units

norm = np.linalg.norm


def centres(ctx):
    """Vote from opposite gable midpoints and crossings of observed creases."""
    axes = ctx.axes[:2]
    uv = ctx.ring @ axes.T
    bounds = (uv.min(0) + uv.max(0)) / 2 @ axes
    rim = ctx.ring + 0.5 * ctx.sides
    size = norm(ctx.sides, axis=1)
    tangent = units(ctx.sides)
    i, j = np.triu_indices(len(size), 1)
    delta = rim[j] - rim[i]
    valid = (np.minimum(size[i], size[j]) >= 2.4) & (abs((units(delta) * tangent[i]).sum(1)) < 0.22)
    valid &= (tangent[i] * tangent[j]).sum(1) < -0.99
    valid &= abs(size[i] - size[j]) < 0.26 * np.maximum(size[i], size[j])
    opposite = (rim[i[valid]] + rim[j[valid]]) / 2
    # Intersections of two observed eave-aligned caps or two diagonal seams.
    s = ctx.segments[:36]
    a, b = s.transpose(1, 0, 2)
    u = units(b - a)
    i, j = np.triu_indices(len(s), 1)
    det = cross(u[i], u[j])
    dot = abs(u @ axes.T).max(1)
    ok = (abs(det) > 0.55) & ((dot[i] > 0.966) == (dot[j] > 0.966))
    i, j, det = i[ok], j[ok], det[ok]
    t = cross(a[j] - a[i], u[j]) / det
    q = a[i] + t[:, None] * u[i]
    spans = norm(b - a, axis=1)
    gap = norm(q[:, None, None] - s[np.column_stack([i, j])], axis=3).min(2)
    keep = gap.max(1) < 1.6
    strength = np.sqrt(spans[i] * spans[j]) / (0.45 + gap.sum(1))
    order = np.flatnonzero(keep)[np.argsort(-strength[keep], kind="stable")[:18]]
    candidates = np.vstack([bounds, opposite, q[order]])
    candidates = candidates[shapely.contains_xy(ctx.shape.buffer(-1.35), *candidates.T)]
    if not len(candidates):
        return candidates
    distance = norm(candidates[:, None] - candidates, axis=2)
    return candidates[~np.tril(distance < 0.13, -1).any(1)][:12]


def project(ctx, origin, angle):
    """Eight rays in cyclic order, even are crests, odd are valleys."""
    n = len(angle)
    c = np.cos(angle)
    s = np.sin(angle)
    uv = np.broadcast_to(ctx.axes, (n, 4, 2))
    oblique = np.stack([c, s, -c, s, -c, -s, c, -s], 1).reshape(n, 4, 2) @ ctx.axes[:2]
    vectors = np.stack([uv, oblique], 2).reshape(-1, 2)
    start = np.repeat(origin, 8, axis=0)
    reach = image.to_edge(ctx, np.stack([start, start + vectors], 1))
    return (start + vectors * reach[:, None]).reshape(-1, 8, 2)


def support(scene, start, stop):
    """How much of each line can be followed, counting parallel responses only once."""
    raw = scene.segments
    v = units(raw[:, 1] - raw[:, 0])
    u = units(stop - start)
    length = norm(stop - start, axis=1)
    fit = abs(u @ v.T)
    rel = raw[None] - start[:, None, None]
    lat = abs(cross(rel, u[:, None, None])).mean(2)
    along = (rel * u[:, None, None]).sum(3) / length[:, None, None]
    hi = along.max(2)
    lo = along.min(2)
    w = np.exp(-np.square(lat / 0.34) - (1 - fit) / 0.012)
    fraction = np.clip(np.minimum(hi, 1) - np.maximum(lo, 0), 0, 1)
    samples = np.linspace(0.05, 0.95, 12)
    covered = np.stack([np.max(w * ((lo < q) & (hi > q)), axis=1) for q in samples], 1)
    return np.column_stack(
        [
            covered.mean(1),
            covered[:, :4].mean(1),
            covered[:, -4:].mean(1),
            (fraction * w).max(1),
            (fraction * w).sum(1),
        ]
    )


def strips(scene, start, stop):
    u = units(stop - start)
    t = np.linspace(0.09, 0.91, 15)
    mid = start[:, None] * (1 - t[:, None]) + stop[:, None] * t[:, None]
    normal = u[:, ::-1] * [-1, 1]
    levels = np.array([-0.54, -0.23, 0, 0.23, 0.54])
    grid = mid[:, :, None] + normal[:, None, None] * levels[None, :, None]
    xy = (grid / scene.g + scene.offset).astype("f4").reshape(len(start), -1, 2)
    sample = cv2.remap(scene.rgb, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a, b, c, d, e = (
        sample.astype(float)
        .reshape(len(start), len(t), 5, 3)
        .transpose(
            2,
            0,
            1,
            3,
        )
        .mean(-1)
    )
    parts = []
    for diff in (e - a, d - b, c - (b + d) * 0.5):
        parts.extend(
            [
                abs(diff.mean(1)),
                abs(diff).mean(1),
                abs(diff.mean(1)) / (2 + abs(diff).mean(1)),
                np.median(abs(diff), axis=1),
                (abs(diff) >= 6).mean(1),
            ]
        )
    return np.column_stack(parts)


def features(ctx, o, tips):
    """One sector sees its flanking crests, neighbours and opposite pitch."""
    a = np.repeat(o, 8, axis=0)
    b = tips.reshape(-1, 2)
    evidence = support(ctx, a, b)
    length = norm(b - a, axis=1)
    nearest = norm(b[:, None] - ctx.ring, axis=2).min(1)
    on_crease = abs(cross(units(b - a), ctx.axes[0]))
    departure = np.minimum(on_crease, abs(units(b - a) @ ctx.axes[0]))
    stats = np.column_stack([evidence, strips(ctx, a, b), length, nearest, departure]).reshape(
        len(o), 8, -1
    )
    d = stats[:, 1::2]
    r = stats[:, ::2]
    other = np.roll(r, -1, 1)
    prev = np.roll(d, 1, 1)
    follow = np.roll(d, -1, 1)
    # Invariance to a quarter turn, reflection and direction of polygon traversal.
    pieces = [
        d,
        np.minimum(r, other),
        np.maximum(r, other),
        np.roll(d, 2, 1),
        np.maximum(prev, follow),
        np.minimum(prev, follow),
    ]
    global_info = np.column_stack(
        [
            np.full(len(o), ctx.mixed),
            np.full(len(o), len(ctx.ring)),
            np.full(len(o), ctx.shape.area / ctx.shape.minimum_rotated_rectangle.area),
            r[:, :, 0].mean(1),
            d[:, :, 0].mean(1),
            d[:, :, 0].min(1),
        ]
    )
    pieces.append(np.repeat(global_info[:, None], 4, axis=1))
    return np.concatenate(pieces, axis=2).astype("f4")


def proposals(ctx):
    if (
        ctx is None
        or len(ctx.ring) > 32
        or any(Polygon(ring).area > 0.025 for ring in ctx.shape.interiors)
    ):
        return
    origin = centres(ctx)
    if not len(origin):
        return
    # Unequal opposing spans can be from gable overhangs. Do not impose
    # a pitch ratio from the full bounding box of the building.
    angles = np.deg2rad([45, 42.5, 47.5, 40, 50, 35, 55, 32, 58, 28, 62, 22, 68])
    o = np.repeat(origin, len(angles), axis=0)
    theta = np.tile(angles, len(origin))
    tips = project(ctx, o, theta)
    size = norm(tips - o[:, None], axis=2)
    keep = (size.min(1) > 1.34) & (size.max(1) < 28)
    if keep.any():
        o, tips = o[keep], tips[keep]
        return o, tips, features(ctx, o, tips)
