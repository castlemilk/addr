"""Infer full roof spans from aerial crease votes, gable ends and returning eaves."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from shapely import covers, linestrings
from shapely.affinity import affine_transform

from . import roof_line_field as parent
from .small_roof_elbows import probabilities

ROLES = ("valley", "ridge")
VERSION = "pitch-junction-spans-v2"
CARD = Path(__file__).parent / "data/fold-model" / (VERSION + ".json")


def vote_maps(session, pixels):
    """Bring each rotated vote back to the input frame before averaging offsets."""
    rotated = []
    for k in range(4):
        raw = parent.maps(session, np.rot90(pixels, k)).reshape(2, 6, parent.SIZE, parent.SIZE)
        raw = np.rot90(raw, -k, axes=(-2, -1)).copy()
        for _ in range(k):
            dx = raw[:, 2].copy()
            raw[:, 2] = -raw[:, 3]
            raw[:, 3] = dx
        if k % 2:
            raw[:, 4:6] *= -1
        raw[:, :2] = 1 / (1 + np.exp(-raw[:, :2].clip(-30, 30)))
        rotated.append(raw)
    votes = np.stack(rotated)
    mean = votes.mean(0)
    weights = votes[:, :, :1] ** 2
    mean[:, 2:] = (weights * votes[:, :, 2:]).sum(0) / np.maximum(weights.sum(0), 1e-8)
    return mean


def decoded(planes):
    """Group votes by centre and unoriented axis, so adjoining branches stay distinct."""
    y, x = np.where(planes[0, ::2, ::2] > 0.09)
    y, x = y * 2, x * 2
    score = planes[0, y, x]
    mid = np.stack((x, y), axis=1) + 32 * planes[2:4, y, x].T
    doubled = planes[4:6, y, x].T
    size = 64 * np.linalg.norm(doubled, axis=1)
    theta = 0.5 * np.arctan2(doubled[:, 1], doubled[:, 0]) % np.pi
    valid = (size >= 4) & (size < 175) & (mid.min(1) >= 0) & (mid.max(1) < parent.SIZE)
    mid, size, theta, score = (v[valid] for v in (mid, size, theta, score))
    if not len(mid):
        return []
    bins = 12
    hist = np.zeros((bins, 32, 32), np.float32)
    angles = np.rint(theta * bins / np.pi).astype(int) % bins
    mx, my = (mid / 4).astype(int).T
    np.add.at(hist, (angles, my, mx), score**1.4)
    hist = np.stack([cv2.GaussianBlur(x, (3, 3), 0.8) for x in hist])
    hist = hist + 0.45 * (np.roll(hist, -1, axis=0) + np.roll(hist, 1, axis=0))
    maxima = np.stack([cv2.dilate(x, np.ones((3, 3), np.uint8)) for x in hist])
    peaks = np.argwhere(
        (hist >= np.maximum.reduce([maxima, np.roll(maxima, 1, 0), np.roll(maxima, -1, 0)]) - 1e-6)
        & (hist > 0.045)
    )
    result = []
    for a, i, j in sorted(peaks, key=lambda p: -hist[tuple(p)])[:55]:
        d2 = ((mid - [j * 4 + 2, i * 4 + 2]) ** 2).sum(1)
        close = (d2 < 8**2) & (np.abs(np.cos(theta - a * np.pi / bins)) > 0.94)
        if not close.any():
            continue
        w = score[close] ** 1.5 * np.exp(-d2[close] / 45)
        center = np.average(mid[close], axis=0, weights=w)
        dirs = np.stack((np.cos(2 * theta[close]), np.sin(2 * theta[close])), axis=1)
        dx, dy = np.average(dirs, axis=0, weights=w)
        ang = 0.5 * np.arctan2(dy, dx)
        u = np.array([np.cos(ang), np.sin(ang)])
        half = np.average(size[close], weights=w) * 0.5
        result.append((center - half * u, center + half * u))
    y, x = np.where(
        (planes[1] >= cv2.dilate(planes[1], np.ones((7, 7), np.uint8)) - 1e-7) & (planes[1] > 0.14)
    )
    for idx in np.argsort(-planes[1, y, x])[:24]:
        i, j = y[idx], x[idx]
        d = planes[4:6, i, j]
        angle = 0.5 * np.arctan2(d[1], d[0])
        half = 32 * np.linalg.norm(d) * np.array([np.cos(angle), np.sin(angle)])
        center = np.array([j, i]) + 32 * planes[2:4, i, j]
        result.append((center - half, center + half))
    return result


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def contacts(origin, direction, edges):
    """Signed intersections of a ray with all finite segments."""
    e = edges[:, 1] - edges[:, 0]
    delta = edges[:, 0] - origin
    denom = cross(direction, e)
    ok = abs(denom) > 1e-6
    t = cross(delta, e) / np.where(ok, denom, 1)
    v = cross(delta, direction) / np.where(ok, denom, 1)
    return t[ok & (v >= -1e-6) & (v <= 1.000001)]


def outlines(roof, metres):
    ring = np.asarray(roof.exterior.coords)[:-1]
    edges = np.stack((ring, np.roll(ring, -1, axis=0)), axis=1)
    all_edges = [edges]
    for hole in roof.interiors:
        p = np.asarray(hole.coords)
        all_edges.append(np.stack((p[:-1], p[1:]), axis=1))
    physical = list(edges)
    # A surveyed gable end can consist of two nearly collinear eave edges.
    for i in range(len(ring)):
        a, b, c = ring[[i, (i + 1) % len(ring), (i + 2) % len(ring)]]
        v, w = b - a, c - b
        if v @ w > 0.986 * np.linalg.norm(v) * np.linalg.norm(w):
            physical.append([a, c])
    physical = np.asarray(physical)
    v = physical[:, 1] - physical[:, 0]
    length = np.linalg.norm(v, axis=1)
    use = length * metres >= 1.6
    physical, v, length = physical[use], v[use], length[use]
    direction = v / length[:, None]
    d1 = ring - np.roll(ring, 1, axis=0)
    d2 = np.roll(ring, -1, axis=0) - ring
    sign = 1 if roof.exterior.is_ccw else -1
    notches = sign * cross(d1, d2) < -0.1 * np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1)
    inward = d1 / np.maximum(np.linalg.norm(d1, axis=1, keepdims=True), 1e-6) - d2 / np.maximum(
        np.linalg.norm(d2, axis=1, keepdims=True), 1e-6
    )
    return np.concatenate(all_edges), physical, direction, ring[notches], inward[notches]


def options(pixels, roof, metres, votes):
    """Generate fresh spans even when the earlier graph provides no candidate endpoints."""
    boundary, sides, axes, notches, inward = outlines(roof, metres)
    lines = []

    def add(a, b, family):
        if np.linalg.norm(b - a) * metres >= 0.95:
            lines.append((a, b, family))

    def chord(center, u):
        hits = contacts(center, u, boundary)
        left, right = hits[hits < -0.02], hits[hits > 0.02]
        if len(left) and len(right):
            return np.stack((center + left.max() * u, center + right.min() * u))
        return None

    ridge_support = []
    for role, planes in enumerate(votes):
        for a, b in decoded(planes):
            delta = b - a
            length = np.linalg.norm(delta)
            if length * metres < 0.9:
                continue
            u = delta / length
            center = (a + b) / 2
            add(a, b, role)
            if role == 1 and len(ridge_support) < 36:
                ridge_support.append((a, b))
            limits = chord(center, u)
            if limits is not None:
                p, q = limits
                # Snap a truncated vote to an actual eave at either end.
                if np.linalg.norm(p - a) * metres < 2:
                    add(p, b, role)
                if np.linalg.norm(q - b) * metres < 2:
                    add(a, q, role)
                if np.linalg.norm(p - a) * metres < 2 and np.linalg.norm(q - b) * metres < 2:
                    add(p, q, role)
    gray = cv2.cvtColor(pixels[:, :, :3], cv2.COLOR_RGB2GRAY)

    def extend(a, b, family):
        size = np.linalg.norm(b - a)
        if size * metres < 1.4:
            return
        u = (b - a) / size
        limits = chord((a + b) / 2, u)
        if limits is None:
            return
        p, q = limits
        add(p, q, family)
        if family == 2:
            add(a, b, family)
            add(p, b, family)
            add(a, q, family)

    visible = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if visible is not None:
        visible = visible.reshape(-1, 2, 2)
        order = np.argsort(-np.linalg.norm(visible[:, 1] - visible[:, 0], axis=1))
        for a, b in visible[order[:42]]:
            extend(a, b, 2)
    for i, (side, v) in enumerate(zip(sides, axes, strict=True)):
        center = side.mean(0)
        perp = np.array([-v[1], v[0]])
        # A full gable axis starts between its eaves and follows a long sidewall.
        directions = [perp]
        for j in np.argsort(-np.linalg.norm(sides[:, 1] - sides[:, 0], axis=1)):
            u = axes[j]
            if abs(v @ u) < 0.29 and all(abs(u @ p) < 0.9992 for p in directions):
                directions.append(u)
            if len(directions) >= 4:
                break
        for u in directions:
            hits = contacts(center, u, boundary)
            for s in (1, -1):
                forward = hits[hits * s > 0.35] * s
                if len(forward):
                    add(center, center + s * forward.min() * u, 3)
        for other, w in zip(sides[i + 1 :], axes[i + 1 :], strict=True):
            if v @ w > -0.975:
                continue
            # Opposing eaves define the centre of their overlapping plan interval.
            pos = (other - side[0]) @ v
            lo = max(0, pos.min())
            hi = min(np.linalg.norm(side[1] - side[0]), pos.max())
            if (hi - lo) * metres < 1.8:
                continue
            perpendicular = perp * ((other.mean(0) - center) @ perp) * 0.5
            a, b = side[0] + lo * v + perpendicular, side[0] + hi * v + perpendicular
            add(a, b, 4)
            extend(a, b, 4)
    rails = np.asarray(ridge_support).reshape(-1, 2, 2)
    for p, axis in zip(notches, inward, strict=True):
        u = axis / np.linalg.norm(axis)
        for ang in (0, -12, 12, -24, 24):
            co, si = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
            v = np.array([co * u[0] - si * u[1], si * u[0] + co * u[1]])
            hits = contacts(p, v, boundary)
            forward = hits[hits > 0.4]
            if not len(forward):
                continue
            end = forward.min()
            ts = contacts(p, v, rails)
            targets = list(np.unique(np.round(ts[(ts > 1 / metres) & (ts <= end + 0.05)], 1)))[:8]
            targets.extend(end * f for f in (0.22, 0.36, 0.5, 0.68, 1))
            for t in targets:
                add(p, p + t * v, 5)
    if not lines:
        return np.empty((0, 2, 2)), np.empty(0, int)
    xy = np.array([[a, b] for a, b, _ in lines])
    family = np.array([f for _, _, f in lines])
    # Do not draw through a courtyard, an open step, or the outside of the roof.
    valid = covers(roof.buffer(0.12), linestrings(xy))
    xy, family = xy[valid], family[valid]
    flipped = xy[:, 0, 0] > xy[:, 1, 0]
    xy[flipped] = xy[flipped, ::-1]
    _, ix = np.unique(np.rint(xy * 2).reshape(-1, 4), axis=0, return_index=True)
    return xy[ix], family[ix]


def features(pixels, roof, metres, votes, xy, family):
    if not len(xy):
        return np.empty((0, 0), np.float32)
    a, b = xy[:, 0], xy[:, 1]
    delta = b - a
    size = np.linalg.norm(delta, axis=1)
    u = delta / size[:, None]
    mid = (a + b) / 2
    n = np.stack((-u[:, 1], u[:, 0]), axis=1)
    path = a[:, None] + delta[:, None] * np.linspace(0.045, 0.955, 17)[None, :, None]
    edge, sides, axes, notches, _ = outlines(roof, metres)
    cols = [size * metres, *(family == i for i in range(6))]

    def nearest(points):
        if not len(points):
            return np.full(len(xy), 40.0)
        return np.linalg.norm(xy[:, :, None] - points[None, None], axis=-1).min(2) * metres

    def both(values):
        return [values.min(1), values.max(1)] if values.ndim == 2 else [values, values]

    cols += both(nearest(edge[:, 0])) + both(nearest(notches))
    if len(axes):
        cols.append(abs(u @ axes.T).max(1))
    else:
        cols.append(np.zeros(len(xy)))

    def sample(f, p):
        return parent._sample(f, p)

    for p in votes:
        line = sample(p[0], path)
        centers = sample(p[1], path)
        flank = np.stack([sample(p[0], path + d * n[:, None] / metres) for d in (-0.55, 0.55)])
        dx, dy, c, s = (sample(z, path) for z in p[2:])
        centers_xy = path + 32 * np.stack((dx, dy), axis=-1)
        centerdist = np.linalg.norm(centers_xy - mid[:, None], axis=-1) * metres
        expected = np.stack((u[:, 0] ** 2 - u[:, 1] ** 2, 2 * u[:, 0] * u[:, 1]), axis=1)
        vote_size = np.hypot(c, s)
        align = (c * expected[:, 0, None] + s * expected[:, 1, None]) / (vote_size + 0.0001)
        cols += [
            line.mean(1),
            np.quantile(line, 0.20, axis=1),
            line.max(1),
            centers.max(1),
            sample(p[1], mid),
            flank.max(0).mean(1),
            centerdist.mean(1),
            np.quantile(centerdist, 0.25, axis=1),
            align.mean(1),
            (line * align).mean(1),
            np.abs(64 * vote_size - size[:, None]).mean(1) * metres,
        ]
    gray = cv2.cvtColor(pixels[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    gray = cv2.GaussianBlur(gray, (3, 3), 0.7)
    for offset in (0.24, 0.64):
        left = sample(gray, path + offset * n[:, None] / metres)
        right = sample(gray, path - offset * n[:, None] / metres)
        diff = left - right
        cols.extend([abs(diff).mean(1), abs(diff.mean(1)), np.std(diff, axis=1)])
    return np.column_stack(cols).astype(np.float32)


def chip_observation(session, pixels, roof, metres):
    votes = vote_maps(session, pixels)
    xy, family = options(pixels, roof, metres, votes)
    return xy, features(pixels, roof, metres, votes, xy, family), family


def observation(session, photo, roof, g):
    pixels, origin, step = parent.chip(photo, roof, g)
    polygon = affine_transform(roof, [1 / step, 0, 0, 1 / step, *(-origin / step)])
    xy, x, family = chip_observation(session, pixels, polygon, g * step)
    return xy * step + origin, x, family


def pool(session, heads, photo, roof, g):
    xy, x, family = observation(session, photo, roof, g)
    if not len(xy):
        return []
    scores = np.stack([probabilities(x, heads[k]) for k in ROLES])
    winner = scores.argmax(0)
    items = [
        dict(
            kind=ROLES[k],
            points=q.round(5).tolist(),
            score=round(float(scores[k, i]), 6),
            family=int(family[i]),
        )
        for i, (k, q) in enumerate(zip(winner, xy, strict=True))
    ]
    return sorted(items, key=lambda line: -line["score"])


def registered():
    card = json.loads(CARD.read_bytes())
    if (
        card["version"] != VERSION
        or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != card["engine"]
    ):
        raise ValueError("Pitch junction model differs from the registered version")
    return (
        parent._session(CARD.with_suffix(".onnx"), card["weights"]),
        parent.segment_heads(CARD.with_suffix(".npz"), card["selector"]),
        card,
    )


def additions(photo, roof, g, prior, *, audit=None):
    session, heads, card = registered()
    candidates = pool(session, heads, photo, roof, g)
    if audit is not None:
        audit.extend(candidates)
    return parent.select(candidates, card["thresholds"], g, prior=prior)
