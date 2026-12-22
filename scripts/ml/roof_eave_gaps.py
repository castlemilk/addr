"""Bridge a localized indentation with the same supporting eave at both ends."""

from dataclasses import dataclass

import numpy as np
from shapely import Polygon
from shapely.geometry.polygon import orient

from .roof_visible_eaves import bearing, direction, norm, traces, wrap


@dataclass
class Gap:
    patch: Polygon
    proposal: Polygon
    support: np.ndarray
    segment: np.ndarray
    height: float
    width: float


def proposals(p, g):
    if not p.is_valid or p.is_empty:
        return []
    p = orient(p)
    xy = np.asarray(p.exterior.coords)[:-1]
    if len(xy) < 5 or len(xy) > 90:
        return []
    axis = bearing(p.simplify(0.24 / g))
    pts = np.vstack([xy, xy])
    d = np.roll(pts, -1, axis=0) - pts
    lengths = norm(d)
    phis = direction(d)
    unit = d / np.maximum(lengths[:, None], 1.0e-10)
    angles = np.degrees(abs(np.angle(np.exp(1j * (phis - np.roll(phis, 1))))))
    result = []
    for i in range(len(xy)):
        j = i + np.arange(2, min(12, len(xy) - 1))
        delta = pts[j] - pts[i]
        valid = (norm(delta) * g >= 1.25) & (norm(delta) * g < 12.0)
        for end in j[valid]:
            a = pts[i]
            b = pts[end]
            v = b - a
            span = norm(v)
            u = v / span
            normal = np.array([-u[1], u[0]])
            chain = pts[i : end + 1]
            values = (chain - a) @ normal
            depth = values.max()
            if (
                depth * g < 0.30
                or depth * g > 2.95
                or values.min() < -1e-5
                or depth > 0.68 * span
            ):
                continue
            if np.min(unit[i:end] @ u) < -0.38:
                continue
            dev = abs(wrap(direction(u) - axis))
            if dev > np.deg2rad(28):
                continue
            gap = Polygon(chain)
            if not gap.is_valid or gap.area * g * g < 0.28 or gap.area > 0.235 * p.area:
                continue
            # The replacement must be a single line between two original vertices.
            new = Polygon(pts[end : i + len(xy) + 1], p.interiors)
            if not new.is_valid or abs(new.area - p.area - gap.area) > 1.0e-4:
                continue
            a_diff = np.arccos(np.clip(np.array([unit[i - 1] @ u, unit[end] @ u]), -1, 1))
            internal = angles[i + 1 : end]
            right = np.sum(abs(internal - 90) < 12)
            features = [
                span * g,
                depth * g,
                depth / span,
                dev,
                gap.area / (span * depth),
                gap.area / p.area,
                min(a_diff),
                max(a_diff),
                np.max(internal),
                np.mean(internal),
                right,
                np.sum(lengths[i:end]) / span,
                (new.length - p.length) * g,
                np.sum(angles[: len(xy)] < 52) / len(xy),
                np.average(abs(wrap(phis[i:end] - direction(u))), weights=lengths[i:end]),
                min(values[1], values[-2]) * g,
                abs(values[1] - values[-2]) * g,
            ]
            result.append(
                Gap(
                    gap,
                    new,
                    np.array(features),
                    np.stack([a, b]),
                    float(depth * g),
                    float(span * g),
                )
            )
    return result


def evidence(choices, rgb, g, model):
    if not choices:
        return []
    seg = np.stack([c.segment for c in choices])
    dirs = seg[:, 1] - seg[:, 0]
    normal = np.column_stack([dirs[:, 1], -dirs[:, 0]]) / norm(dirs)[:, None]
    positions = np.linspace(-0.15, 1.15, 19)
    pts = seg[:, 0, None, :] + positions[None, :, None] * dirs[:, None, :]
    radius = int(np.ceil(0.92 / g))
    scores, rel = traces(
        rgb, g, pts.reshape(-1, 2), np.repeat(normal, len(positions), axis=0), model, radius
    )
    ss = scores.reshape(len(choices), len(positions), -1)
    rr = rel.reshape(len(choices), -1)
    result = []
    for s, w, q in zip(ss, rr, choices, strict=True):
        # Allow a small common registration error. It is never applied to the source polygon.
        profile = np.average(s, 0, weights=w)
        best = int(profile.argmax())
        split = np.array(
            [
                np.average(part, 0, weights=wv)
                for part, wv in zip(np.split(s, [6, 13]), np.split(w, [6, 13]), strict=True)
            ]
        )
        center = profile[radius - 2 : radius + 3].max()
        core = split[:, best]
        x = [
            center,
            profile.max(),
            abs(best - radius) * g,
            core.min(),
            core.max(),
            core[1],
            min(core[0], core[-1]),
            np.ptp(split.argmax(1)) * g,
            w.mean(),
            w[5:-5].mean(),
            np.mean(s[:, best] > 0.44),
            np.max(profile) - np.median(profile),
        ]
        result.append(np.r_[q.support, x])
    return result


def select(p, choices, scores, cutoff, frame=None):
    def rank(i):
        q = choices[i]
        return (scores[i] - 0.5) * q.height * min(1, q.width / 3)

    for i in sorted(range(len(choices)), key=rank, reverse=True):
        candidate = choices[i]
        if scores[i] < cutoff:
            continue
        if frame is not None and (candidate.patch - frame).area > 0.01:
            continue
        return candidate.proposal, i
    return p, None
