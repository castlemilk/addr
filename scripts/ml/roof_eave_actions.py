"""Offer rigid alignment and single-edge alternatives without altering unrelated corners."""

from dataclasses import dataclass

import numpy as np
from shapely import Polygon, affinity

from . import roof_eave_realign as m


@dataclass
class Alternative:
    edge: int
    width: float
    slope: float
    q: Polygon
    vector: np.ndarray
    quality: float
    kind: str


def score_parts(v):
    a = v[:, 0]
    start, middle, end = np.array_split(a, 3)
    return np.r_[
        v.mean(0),
        a.std(),
        np.min(a),
        np.max(a),
        min(start.mean(), end.mean()),
        middle.mean(),
        abs(start.mean() - end.mean()),
        np.mean(a > 0.48),
        np.mean(v[:, 3] - v[:, 4]),
        np.std(v[:, 3] - v[:, 4]),
        np.mean(v[:, 1] > 0.52),
    ]


def stability(edges, shift, excluding=None):
    useful = [s for s in edges if s.index != excluding]
    vote = np.array([m.samples(e, shift)[:, 0].mean() for e in useful])
    strength = np.array([e.at.max() for e in useful])
    residual = np.array([m.DX[e.at.argmax()] - e.n @ shift for e in useful])
    return np.r_[
        vote.mean(),
        vote.std(),
        np.min(vote),
        np.median(vote),
        np.mean(vote > 0.53),
        np.mean(strength - vote),
        np.mean(abs(residual) < 0.3),
        np.median(abs(residual)),
    ]


def alternatives(row):
    edges, p, g = row["edges"], row["p"], row["g"]
    if len(edges) < 3:
        return [], np.zeros(2)
    shift = m.offsets(edges)
    start = np.zeros(2)
    common = stability(edges, shift)
    base = stability(edges, start)
    shift_stats = []
    results = []
    size = p.area * g * g
    a = m.frame(p)
    for e in edges:
        i, L = e.index, e.length
        other = [x for x in edges if x.index != i]
        delta = m.offsets(other)
        shift_stats.append(m.norm(shift - delta))
        if L < 2.3:
            continue
        # Never fit a single arbitrary line through an unobserved crop.
        if "frame" in row:
            from shapely.geometry import LineString

            segment = LineString([a[i], a[(i + 1) % len(a)]])
            if (
                segment.intersection(row["frame"].boundary.buffer(0.45)).length
                > segment.length * 0.45
            ):
                continue
        at = m.samples(e, delta)
        before = score_parts(at)
        old = e.n @ delta
        metric = e.best - 0.009 * (m.DX[None, :] - old) ** 2
        metric[:, (m.DX - old > -0.22) | (m.DX - old < -3.75)] = -np.inf
        left = a[i] - a[i - 1]
        right = a[(i + 2) % len(a)] - a[(i + 1) % len(a)]
        side = np.array([m.norm(left), m.norm(right)])
        if min(side) * g < 0.33:
            continue
        slant = np.abs([e.u @ left, e.u @ right]) / side
        if max(slant) > 0.78:
            continue
        neighbours = stability(edges, delta, i)
        opposite = [s for s in other if s.n @ e.n < -0.94]
        witness = max([m.samples(s, delta)[:, 0].mean() for s in opposite], default=0.0)
        for _ in range(4):
            v, k = np.unravel_index(metric.argmax(), metric.shape)
            score = float(metric[v, k])
            if score < 0.19:
                break
            metric[:, abs(m.DX - m.DX[k]) < 0.50] = -np.inf
            change = float(m.DX[k] - old)
            slope = float(m.SLANT[v])
            if abs(slope) * L / 2 > abs(change) * 0.90:
                slope = 0.0
            line = m.samples(e, delta, change, slope)
            q = m.move(p, g, i, change, slope)
            if q is None or q.area >= p.area or (q - p).area * g * g > 0.001:
                continue
            after = score_parts(line)
            centre = m.samples(e, delta, change * 0.5, slope * 0.5)
            out = m.samples(e, delta, change - 0.35, slope)
            more = m.samples(e, delta, change + 0.35, slope)
            votes = line[:, 0] - at[:, 0]
            support = e.best[v, k]
            # Both shoulders and the unmodified eaves vote separately. Negative controls
            # include displaced, intact roofs, to penalise shortening one side to fit a shift.
            vec = np.r_[
                L,
                abs(change),
                abs(slope),
                abs(change) / L,
                (p.area - q.area) / p.area,
                min(side) * g,
                max(side) * g,
                min(slant),
                max(slant),
                size,
                len(a),
                m.norm(delta),
                m.norm(shift - delta),
                abs(e.n @ (delta - shift)),
                witness,
                neighbours,
                before,
                after,
                centre.mean(0),
                out.mean(0),
                more.mean(0),
                votes.mean(),
                votes.std(),
                np.mean(votes > 0),
                min(t.mean() for t in np.array_split(votes, 3)),
                support,
                e.best.max() - support,
                e.at[k],
                e.at.max(),
                np.mean(e.at > e.at[k]),
                np.mean(e.at > 0.42),
            ]
            results.append(
                Alternative(i, -change, slope, q, vec, float(after[0] - before[0]), "side")
            )
    if m.norm(shift) > 0.18:
        feats = np.r_[
            m.norm(shift),
            min(shift_stats),
            np.median(shift_stats),
            max(shift_stats),
            np.mean(np.array(shift_stats) < 0.25),
            common,
            base,
            common - base,
            len(edges),
            size,
        ]
        results.append(
            Alternative(
                -1,
                float(m.norm(shift)),
                0,
                affinity.translate(p, *(shift / g)),
                feats,
                float(common[0] - base[0]),
                "rigid",
            )
        )
    return results, shift


def blocked(p, q, others, frame):
    extra = q - p
    if frame is not None and (extra - frame).area > 1e-5:
        return True
    return any(extra.intersection(o).area > 1e-6 for o in others)


def choose(row, opts, scores, thresholds, others=()):
    p = row["p"]
    for j in np.argsort(-np.array(scores)):
        a = opts[j]
        if scores[j] < thresholds[a.kind] or blocked(p, a.q, others, row.get("frame")):
            continue
        return a.q, int(j)
    return p, None
