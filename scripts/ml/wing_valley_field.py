"""Read the learned roof-wide drainage and junction evidence in the original metric frame."""

import cv2
import numpy as np
from PIL import Image
from shapely import covers, distance, linestrings, points

from .direct_valleys import roof_chip
from .intersecting_pitch_evidence import units
from .roof_line_field import _sample


def photograph(session, view, g):
    pixels, origin, step = roof_chip(Image.fromarray(view.rgb), view.roof, view.g)
    x = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype="f4") / 255
    original = session.run(None, {"roof": x})[0][0]
    flipped = session.run(None, {"roof": np.ascontiguousarray(x[:, :, :, ::-1])})[0][
        0, :, :, ::-1
    ].copy()
    flipped[5] *= -1
    field = (original + flipped) / 2
    field[:5] = 1 / (1 + np.exp(-np.clip(field[:5], -30, 30)))
    field[5:7] = np.tanh(field[5:7])
    return field, (origin / view.scale + view.origin) * g, step * g / view.scale


def line_values(reader, paths, stations):
    field, origin, step = reader
    delta = paths[:, 1] - paths[:, 0]
    xy = paths[:, :1] + stations[None, :, None] * delta[:, None]
    return _sample(field[0], (xy - origin) / step)


def peaks(values, floor, limit):
    dilated = cv2.dilate(values, np.ones((5, 5), np.uint8))
    y, x = np.nonzero((values >= dilated - 1e-7) & (values >= floor))
    order = np.argsort(-values[y, x], kind="stable")[:limit]
    pts = []
    for i in order:
        xx, yy = x[i], y[i]
        left, top = max(0, xx - 2), max(0, yy - 2)
        patch = values[top : yy + 3, left : xx + 3]
        gy, gx = np.indices(patch.shape)
        weight = np.maximum(0, patch - 0.4 * values[yy, xx]) ** 2
        pts.append(
            [left + (weight * gx).sum() / weight.sum(), top + (weight * gy).sum() / weight.sum()]
        )
    return np.asarray(pts).reshape(-1, 2)


def proposals(reader, shape, rim, crests):
    field, origin, step = reader
    tip = peaks(field[4], 0.045, 45) * step + origin
    # A photographed wing may drain halfway along an otherwise unbroken eave.
    samples = []
    for a, b in rim:
        n = min(240, max(2, int(np.ceil(np.linalg.norm(a - b) / 0.22))))
        samples.extend(a + (np.arange(n) / n)[:, None] * (b - a))
    rim_points = np.array(samples)
    signal = _sample(field[0], (rim_points - origin) / step)
    outlets = []
    for i in np.argsort(-signal, kind="stable"):
        if signal[i] < 0.05 or len(outlets) >= 32:
            break
        p = rim_points[i]
        if not outlets or np.linalg.norm(np.asarray(outlets) - p, axis=1).min() > 0.60:
            outlets.append(p)
    points = np.concatenate(
        [tip, rim[:, 0], np.asarray(outlets).reshape(-1, 2), crests.reshape(-1, 2)]
    )
    _, unique = np.unique(np.rint(points / 0.20), axis=0, return_index=True)
    points = points[np.sort(unique)]
    i, j = np.triu_indices(len(points), 1)
    spans = np.stack([points[i], points[j]], 1)
    length = np.linalg.norm(spans[:, 1] - spans[:, 0], axis=1)
    spans = spans[(length >= 0.78) & (length <= 24)]
    if not len(spans):
        return spans
    v = line_values(reader, spans, np.linspace(0.03, 0.97, 11))
    support = 0.6 * v.mean(1) + 0.4 * np.quantile(v, 0.22, axis=1)
    ix = np.argsort(-support, kind="stable")
    spans = spans[ix[support[ix] >= 0.055][:420]]
    return spans[covers(shape.buffer(0.0005), linestrings(spans))]


def features(reader, paths):
    field, origin, step = reader
    delta = paths[:, 1] - paths[:, 0]
    u = units(delta)
    n = u[:, ::-1] * [-1, 1]
    xy = paths[:, :1] + np.linspace(0.04, 0.96, 15)[None, :, None] * delta[:, None]
    pos = (xy - origin) / step
    mid = _sample(field[0], pos)
    sides = [(xy + sgn * 0.55 * n[:, None] - origin) / step for sgn in (-1, 1)]
    flank = [_sample(field[0], q) for q in sides]
    other = np.maximum.reduce([_sample(field[k], pos) for k in (1, 2, 3)])
    endpoints = _sample(field[4], (paths - origin) / step)
    slope = [
        (_sample(field[5], q) * n[:, 0, None] + _sample(field[6], q) * n[:, 1, None]) for q in sides
    ]
    trough = np.minimum(-slope[0], slope[1])
    return np.column_stack(
        [
            mid.mean(1),
            np.quantile(mid, 0.2, axis=1),
            mid.max(1),
            np.minimum(mid[:, :4].mean(1), mid[:, -4:].mean(1)),
            (mid - np.maximum(*flank)).mean(1),
            (mid - other).mean(1),
            _sample(field[3], pos).mean(1),
            endpoints.min(1),
            endpoints.max(1),
            trough.mean(1),
            np.quantile(trough, 0.2, axis=1),
            np.quantile(trough, 0.8, axis=1),
        ]
    )


def drainage_geometry(paths, shape, graph, g):
    """Measure the two different ends of an outlet against actual eaves and crest ends."""
    rim = shape.simplify(0.24, preserve_topology=True)
    bends = []
    for index, ring in enumerate([rim.exterior, *rim.interiors]):
        corners = np.asarray(ring.coords[:-1])
        a = units(np.roll(corners, 1, axis=0) - corners)
        b = units(np.roll(corners, -1, axis=0) - corners)
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        sign = (1 if ring.is_ccw else -1) * (-1 if index else 1)
        pick = sign * cross > 0.35
        bends.extend(zip(corners[pick], -units((a + b)[pick]), strict=True))
    ends = paths.reshape(-1, 2)
    border = distance(shape.boundary, points(ends)).reshape(-1, 2)
    count = len(paths)
    directions = units(paths[:, 1] - paths[:, 0])
    if bends:
        corners, axes = map(np.asarray, zip(*bends, strict=True))
        sep = np.linalg.norm(ends[:, None] - corners, axis=2)
        ix = sep.argmin(1)
        gap = sep[np.arange(len(ends)), ix].reshape(-1, 2)
        agree = (np.stack([directions, -directions], axis=1) * axes[ix].reshape(-1, 2, 2)).sum(2)
    else:
        gap = np.full((count, 2), 24.0)
        agree = np.zeros((count, 2))
    # Stepped outlets and smooth outlets use the same orientation at training and inference.
    side = np.argmin(np.minimum(gap, 2 + border), axis=1)
    ix = np.arange(count)
    other = 1 - side
    cols = [
        gap[ix, side],
        gap[ix, other],
        agree[ix, side],
        agree[ix, other],
        border[ix, side],
        border[ix, other],
        np.full(count, len(bends)),
    ]
    for kind in ("ridge", "hip", "valley"):
        known = (
            np.array(
                [np.array(q["points"])[[0, -1]] for q in graph["lines"] if q["kind"] == kind]
            ).reshape(-1, 2, 2)
            * g
        )
        if len(known):
            vertices = known.reshape(-1, 2)
            directions2 = np.repeat(units(known[:, 1] - known[:, 0]), 2, axis=0)
            ds = np.linalg.norm(ends[:, None] - vertices, axis=2)
            # Exclude a line matching itself when scoring or withdrawing an existing span.
            # A coincident endpoint can still be a junction with another crest.
            d = known[:, 1] - known[:, 0]
            angular = np.abs(directions @ units(d).T)
            if kind == "valley":
                same = (
                    np.linalg.norm(paths[:, :, None] - vertices[None, None], axis=3)
                    .reshape(count, 2, -1, 2)
                    .min(3)
                    .max(1)
                    < 0.35
                ) & (angular > 0.95)
                ds = np.where(np.repeat(np.repeat(same, 2, axis=1), 2, axis=0), 40, ds)
            nearest = ds.argmin(1)
            near = ds[np.arange(len(ds)), nearest].reshape(-1, 2)
            alignment = np.abs(
                (directions[:, None] * directions2[nearest].reshape(-1, 2, 2)).sum(2)
            )
        else:
            near = np.full((count, 2), 30.0)
            alignment = np.zeros((count, 2))
        cols.extend(
            [
                near[ix, side],
                near[ix, other],
                alignment[ix, side],
                alignment[ix, other],
                np.full(count, len(known)),
            ]
        )
    return np.column_stack(cols).clip(-1, 30)
