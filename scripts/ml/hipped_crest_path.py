"""Locate both ends of an adjoining crest from opposing eaves and photographed hip diagonals."""

import json
from functools import lru_cache

import cv2
import numpy as np

from . import joined_gable_field as field
from . import ridge_selection as parent

geo = parent.base


def sections(roof, origins, u):
    """Find the first exterior or courtyard on either side of every sampling station."""
    n = geo.normal(u)
    ring = np.concatenate(
        [
            np.stack([np.array(r.coords)[:-1], np.array(r.coords)[1:]], axis=1)
            for r in (roof.exterior, *roof.interiors)
        ]
    )
    x, y = ring @ u, ring @ n
    dx = x[:, 1] - x[:, 0]
    station = (np.asarray(origins) @ u)[:, None]
    t = (station - x[:, 0]) / np.where(abs(dx) < 1e-8, 1.0, dx)
    yy = y[:, 0] + t * (y[:, 1] - y[:, 0]) - (np.asarray(origins) @ n)[:, None]
    hit = (t >= 0) & (t < 1) & (abs(dx) > 1e-8)
    left = np.min(np.where(hit & (yy > 0), yy, np.inf), axis=1)
    right = np.min(np.where(hit & (yy < 0), -yy, np.inf), axis=1)
    return np.stack([right, left], axis=1)


def optical(photo, rays, g):
    """Measure both roof faces along the candidate, continuing past its proposed endpoint."""
    start, end = rays[:, 0], rays[:, 1]
    delta = end - start
    size = np.linalg.norm(delta, axis=1)
    u = delta / np.maximum(0.01, size)[:, None]
    n = np.column_stack([-u[:, 1], u[:, 0]])
    ts = np.linspace(0.08, 0.92, 13)
    mid = start[:, None] + ts[None, :, None] * delta[:, None]
    width = np.array([-0.94, -0.47, -0.19, 0, 0.19, 0.47, 0.94])
    xy = ((mid[:, :, None] + width[None, None, :, None] * n[:, None, None]) / g).astype("float32")
    values = cv2.remap(
        photo,
        xy[..., 0].reshape(-1, 7),
        xy[..., 1].reshape(-1, 7),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).reshape(len(rays), 13, 7, 3)
    x = values.mean(3)
    out = []
    for part in (slice(None), slice(0, 5), slice(-5, None)):
        z = x[:, part]
        contrast = z[:, :, -1] - z[:, :, 0]
        cap = z[:, :, 3] - (z[:, :, 1] + z[:, :, 5]) * 0.5
        out.extend(
            [
                abs(contrast.mean(1)),
                np.abs(contrast).mean(1),
                contrast.std(1),
                abs((z[:, :, 4] - z[:, :, 2]).mean(1)),
                abs(cap.mean(1)),
                np.abs(cap).mean(1),
                abs((z[:, :, 5] - z[:, :, 1]).mean(1)),
            ]
        )
    return np.column_stack(out)


def contacts(walls, anchor, u, positions):
    n = geo.normal(u)
    result = []
    for offset in positions:
        p = anchor + offset * n
        hits = []
        for a, b, direction in walls:
            extent = (b - a) @ n
            if abs(extent) < 0.05 or direction @ u < 0.5:
                continue
            t = (p - a) @ n / extent
            if 0.005 <= t <= 0.995:
                point = a + t * (b - a)
                if abs((point - p) @ u) <= 2.2:
                    hits.append(point)
        if hits:
            q = min(hits, key=lambda z: np.linalg.norm(z - anchor))
            if all(np.linalg.norm(q - v) > 0.10 for v in result):
                result.append(q)
    return result


def half(frame, center, u, original, photo, g):
    span = geo.side_span(frame, center, u)
    if span is None:
        return None
    start, rim = span
    reach = np.linalg.norm(rim - start)
    if reach < 2:
        return None
    n = geo.normal(u)
    widths = sections(
        frame.roof, start + np.array([0.15, 0.33, 0.50, 0.67, 0.82])[:, None] * reach * u, u
    )
    if not np.isfinite(widths).all():
        return None
    w = np.median(widths, axis=0).clip(0.3, 30)
    halfwidth = w.mean()
    first = np.clip((original - start) @ u, 1.8, reach)
    stops = np.r_[
        first, reach, reach - halfwidth * np.array([0.48, 0.62, 0.76, 0.89, 1, 1.16, 1.35])
    ]
    stops = np.asarray(
        [v for i, v in enumerate(stops) if v >= 1.8 and all(abs(v - q) > 0.1 for q in stops[:i])]
    )
    end = start + stops[:, None] * u
    dist_edge = (
        np.linalg.norm(frame.edges[:, 0] - rim, axis=1)
        + np.linalg.norm(frame.edges[:, 1] - rim, axis=1)
        - np.linalg.norm(np.diff(frame.edges, axis=1)[:, 0], axis=1)
    )
    edge = frame.edges[np.argmin(dist_edge)]
    corners = sorted(edge, key=lambda z: (z - rim) @ n)
    geo_x = np.tile(
        [
            reach,
            halfwidth,
            *(w),
            *(widths[:, 1] - widths[:, 0]),
            np.std(widths.sum(1)),
            np.ptp(widths.sum(1)),
            abs((edge[1] - edge[0]) @ u) / max(0.1, np.linalg.norm(edge[1] - edge[0])),
        ],
        (len(end), 1),
    )
    geo_x = np.column_stack([geo_x, stops, stops / reach, (reach - stops) / halfwidth])

    def track(a, b):
        return optical(photo, np.stack(np.broadcast_arrays(a, b), axis=1), g)

    s = np.broadcast_to(start, (len(end), 2))
    main = track(s, end)
    past = track(end + 0.15 * u, end + np.minimum(3.5, np.maximum(0.6, reach - stops))[:, None] * u)
    patterns = []
    for left, right in ((corners[0], corners[1]), (rim - w[0] * n, rim + w[1] * n)):
        a = track(end, left)
        b = track(end, right)
        patterns += [np.minimum(a, b), np.maximum(a, b)]
    return end, np.column_stack([geo_x, main, past, main - past, *patterns]).astype("float32")


def alternatives(frames, walls, base, photo, g):
    at = base[1, 0]
    u = geo.unit(base[1, 1] - at)
    offsets = [0.0]
    # Estimate the centre from uninterrupted local cross sections, even where one roof has a wing.
    for frame, v in zip(frames, (-u, u), strict=True):
        span = geo.side_span(frame, at, v)
        if span is None:
            continue
        mids = at + np.array([0.20, 0.40, 0.60, 0.76])[:, None] * (span[1] - at)
        w = sections(frame.roof, mids, u)
        w = w[np.all(np.isfinite(w), axis=1)]
        if len(w):
            shift = np.median(w[:, 1] - w[:, 0]) * 0.5
            if abs(shift) < 1.6:
                offsets += [shift, shift * 0.5]
    offsets += [-0.85, -0.48, -0.25, 0.25, 0.48, 0.85]
    groups = []
    for c in contacts(walls, at, u, offsets):
        arms = [
            half(fr, c, v, t, photo, g)
            for fr, v, t in zip(frames, (-u, u), (base[0, 0], base[1, 1]), strict=True)
        ]
        if all(a is not None for a in arms):
            groups.append((c, arms))
    return groups


@lru_cache(maxsize=1)
def weights():
    p = field.OUT / "hip-ends.npz"
    if (
        geo.base.core.parent.whole.sha(p)
        != json.loads((field.OUT / "hip-ends.json").read_bytes())["sha256"]
    ):
        raise ValueError("Changed photographed hip-end weights")
    with np.load(p, allow_pickle=False) as a:
        return dict(a)


def choose(groups, original):
    if not groups:
        return original, 0.0, 0.0
    x = np.concatenate([x for _, arms in groups for _, x in arms])
    values = geo.base.core.parent.endpoint_score(weights(), x)
    best_score = -1.0
    best = original
    baseline = None
    k = 0
    for c, arms in groups:
        picks = []
        selected = []
        anchor = []
        for end, _ in arms:
            val = values[k : k + len(end)]
            k += len(end)
            j = int(np.argmax(val))
            selected.append(val[j])
            anchor.append(val[0])
            picks.append(end[j])

        def merit(z):
            return 0.55 * min(z) + 0.45 * np.mean(z)

        if baseline is None:
            baseline = merit(anchor)
        q = merit(selected)
        if q > best_score:
            best_score = q
            best = np.array([[picks[0], c], [c, picks[1]]])
    return best, float(best_score), float(best_score - baseline)


def prepare(image, shell, peer, g):
    frames = [field.metric(s, g) for s in (shell, peer)]
    return frames, geo.shared_edges(*frames), np.asarray(image.convert("RGB"), "float32") / 255, g


def proposal(context, path):
    frames, walls, photo, g = context
    return choose(alternatives(frames, walls, path, photo, g), path)


def resolve(path, original, candidate, policy, reserve=False):
    new, confidence, gain = candidate
    if reserve:
        return new if confidence >= policy["reserve"] else None
    if original is None and confidence < policy["newJoin"]:
        return None
    if confidence >= policy["placement"] and gain >= policy["gain"]:
        return new
    if original is not None and confidence < policy["restore"]:
        return original
    return path
