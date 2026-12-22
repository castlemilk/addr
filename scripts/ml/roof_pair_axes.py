"""Fit one roof-fold axis to competing traces, retaining independently supported neighbours."""

import io
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

from . import roof_fold_review as parent

pair_model = parent.prior
optical = parent.endpoint
continuity = pair_model.continuity
VERSION = "single-roof-fold-axes-v18"
REGISTRATION = parent.REGISTRATION.with_name("roof-pair-axes-v18.json")
TYPES = ("ridge", "valley")
AXIS_FEATURES = (
    "is_ridge",
    "is_valley",
    "original_long",
    "original_short",
    "central",
    "native",
    "span_m",
    "span_fraction",
    "end_overlap",
    "base_span_ratio",
    "gap_m",
    "gap_growth_m",
    "cos_angle",
    "common_end_m",
    "shift_from_long",
    "shift_from_short",
    "shift_difference",
    "max_shift_long",
    "native_overlap",
    "native_full",
    "native_end",
    "native_residual",
    "two_native_peaks",
    "native_long",
    "native_short",
    "centred",
    "contrast",
    "relative_peak",
    "polarity",
    "weakest_quarter",
    "first_cross",
    "second_cross",
    "first_corner",
    "second_corner",
    "near_eave",
    "far_eave",
    "junctions",
    "wing_stations",
    "wing_offset",
    "wing_width",
    "long_junctions",
    "short_junctions",
    "long_optical",
    "short_optical",
    "unique_long_end",
    "unique_short_end",
    "long_score",
    "short_score",
    "short_outside",
    "long_outside",
)


@dataclass
class Axis:
    kind: str
    points: np.ndarray
    features: np.ndarray


@dataclass
class Choice:
    ids: tuple
    indices: tuple
    axes: list
    anchored: bool


def oriented(p, direction):
    return p if (p[1] - p[0]) @ direction >= 0 else p[::-1]


def corridor_distance(p, other, g):
    u, _ = continuity.unit(other)
    offset = np.abs((p - other[0]) @ continuity.perpendicular(u)) * g
    return float(offset.mean()), float(offset.max())


def observation(frame, p, q, band):
    """Find native seams spanning this wing and measure evidence for distinct, coexisting creases."""
    u, length = continuity.unit(p)
    n = continuity.perpendicular(u)
    seams, dirs, lengths = frame.transverse
    good = np.flatnonzero(abs(dirs @ u) >= np.cos(np.deg2rad(9.0)))
    seams, sizes = seams[good], lengths[good] * frame.g
    if not len(seams):
        return [], 0.0
    st = (seams - p[0]) @ u
    lo, hi = st.min(1), st.max(1)
    shared = np.maximum(0.0, np.minimum(hi, length) - np.maximum(lo, 0.0)) * frame.g
    full = length * frame.g
    limits = (q - p[0]) @ n * frame.g
    lateral = (seams - p[0]) @ n * frame.g
    ok = (
        (sizes >= max(1.25, 0.45 * full))
        & (sizes <= 1.6 * full + 0.45)
        & (shared >= 0.46 * full)
        & (shared >= 0.67 * sizes)
        & (lateral.min(1) >= min(0.0, limits.min()) - 0.72)
        & (lateral.max(1) <= max(0.0, limits.max()) + 0.72)
    )
    native = []
    for s, span, common in zip(seams[ok], sizes[ok], shared[ok], strict=True):
        s = oriented(s, u)
        # The same native seam may support both proposals; it only supplies one physical vote.
        offset = min(corridor_distance(s, line, frame.g)[0] for line in (p, q))
        quality = common / full * min(1.0, common / span) / (1.0 + offset)
        native.append((s, float(quality), float(span / full)))
    native.sort(key=lambda e: (-e[1], tuple(e[0].flat)))
    # Count independently separated *full-length* optical peaks on the shared interval.
    sides = []
    for a, b in zip(band[0], band[1], strict=True):
        positions = []
        for s, _, frac in native:
            if frac < 0.65:
                continue
            v, sl = continuity.unit(s)
            t = (a - s[0]) @ u / max(v @ u, 1e-6)
            if 0 <= t <= sl:
                mid = s[0] + t * v
                positions.append(((mid - a) @ n * frame.g, (mid - b) @ n * frame.g))
        sides.append(
            any(
                abs(x[0]) < 0.27 and abs(y[1]) < 0.27 and abs(x[0] - y[0]) > 0.48
                for x in positions
                for y in positions
            )
        )
    return native, float(np.mean(sides))


def span_overlap(p, q, g):
    u, size = continuity.unit(q)
    t = np.sort((p - q[0]) @ u)
    return max(0.0, min(size, t[1]) - max(0.0, t[0])) * g


def proposals(frame, layer, pair):
    rows = layer["lines"]
    i, j = pair.indices
    if rows[i]["kind"] != rows[j]["kind"] or rows[i]["kind"] not in TYPES:
        return None
    if any(rows[k].get("source") not in pair_model.SOURCES for k in (i, j)):
        return None
    xy = [np.asarray(rows[k]["points"], float) for k in (i, j)]
    lengths = [np.linalg.norm(p[1] - p[0]) for p in xy]
    long = int((lengths[1], tuple(xy[1].mean(0))) > (lengths[0], tuple(xy[0].mean(0))))
    ii, jj = ((i, j), (j, i))[long]
    p = xy[long]
    u, length = continuity.unit(p)
    q = oriented(xy[1 - long], u)
    v, short = continuity.unit(q)
    kind = rows[ii]["kind"]
    band = continuity.overlap(p, q, frame.g)
    if band is None:
        return None
    base = pair.features[long]
    x = optical.features(frame, layer, pair)[long]
    start = len(pair_model.FEATURES)
    shared_end = float(np.linalg.norm(p[:, None] - q, axis=2).min() * frame.g)
    anchored = bool(
        kind == "ridge"
        and pair.eligible[long]
        and base[28] >= 2
        and base[29] <= 1
        and base[0] >= 0.65
        and base[0] - base[1] >= 0.32
        and base[33] >= 0.60
        and base[8] >= 0.88
        and length >= 1.20 * short
        and x[start] >= 0.65
        and x[start + 3] >= 0.72
        and max(x[-4:-2]) < 0.55
    )
    native, two = observation(frame, p, q, band)
    full = length * frame.g
    # Interpolating corresponding cross-sections instead of endpoint pairs avoids cutting the
    # photographed ends off a long ridge when the other proposal covers only its middle.
    t = (p - q[0]) @ u / max(v @ u, 1e-6)
    midway = (p + q[0] + t[:, None] * v) / 2.0
    if short / length > 0.90 and base[7] > 0.90 and base[8] > 0.90:
        # Average corresponding gable ends as well as their normal offsets.
        midway = (p + q) / 2.0
    raw = [("long", p), ("short", q), ("centre", midway)]
    for s, _, frac in native[:3]:
        if 0.74 <= frac <= 1.42:
            raw.append(("native", s))
    endmax = min(2.35, max(0.80, full * 0.24))
    others = [r for r in rows if r["id"] not in (rows[ii]["id"], rows[jj]["id"])]
    nodes = [a["point"] for a in layer.get("apexes", [])]
    axes = []
    for method, a in raw:
        if method not in ("long", "short") and not frame.safe.covers(LineString(a)):
            clipped = frame.roof.intersection(LineString(a))
            if clipped.geom_type != "LineString" or clipped.is_empty:
                continue
            trimmed = oriented(np.asarray(clipped.coords)[[0, -1]], u)
            if np.max(np.linalg.norm(a - trimmed, axis=1)) * frame.g > 0.70:
                continue
            a = trimmed
        au, al = continuity.unit(a)
        size = al * frame.g
        if any(np.linalg.norm(a - z.points, axis=1).max() * frame.g < 0.09 for z in axes):
            continue
        if method not in ("long", "short"):
            if (
                not frame.safe.covers(LineString(a))
                or span_overlap(a, p, frame.g) < 0.72 * full
                or np.max(np.linalg.norm(a - p, axis=1)) * frame.g > endmax
            ):
                continue
        displacement = [corridor_distance(a, k, frame.g) for k in (p, q)]
        native_scores = []
        for s, _, _ in native:
            common = span_overlap(s, a, frame.g)
            residual = corridor_distance(s, a, frame.g)[0]
            tails = np.linalg.norm(a - s, axis=1) * frame.g
            native_scores.append(
                (
                    common / max(size, 0.01) * np.exp(-residual / 0.35),
                    common / max(size, 0.01),
                    np.exp(-tails.max() / 1.1),
                    residual,
                )
            )
        best = max(native_scores, default=(0.0, 0.0, 0.0, 2.0))
        row = {"points": a, "kind": kind}
        detail = optical.span(frame, row).values
        junctions = sum(continuity.known_junction(pt, "", au, others, nodes, frame.g) for pt in a)
        # Lateral offsets to the two eaves are linear along the normal on their shared wing.
        wing = pair_model.wing_section(
            frame,
            (
                a[0] + np.linspace(0.17, 0.83, 5)[:, None] * (a[1] - a[0]),
                a[0] + np.linspace(0.17, 0.83, 5)[:, None] * (a[1] - a[0]),
                continuity.perpendicular(au),
            ),
        )
        fx = [
            kind == "ridge",
            kind == "valley",
            method == "long",
            method == "short",
            method == "centre",
            method == "native",
            np.log1p(size),
            size / full,
            span_overlap(a, p, frame.g) / full,
            short / length,
            pair.gap,
            base[10],
            abs(u @ v),
            shared_end,
            displacement[0][0],
            displacement[1][0],
            displacement[1][0] - displacement[0][0],
            displacement[0][1],
            *best,
            two,
            base[25],
            base[26],
            *detail[:5],
            detail[7],
            detail[8],
            detail[5],
            detail[6],
            detail[9],
            detail[10],
            junctions,
            wing[0],
            wing[1],
            np.log1p(wing[3]),
            base[28],
            base[29],
            base[0],
            base[1],
            max(x[-2:]),
            max(x[-4:-2]),
            rows[ii].get("score", 0),
            rows[jj].get("score", 0),
            max(0, 1.0 - base[8]),
            max(0, 1.0 - base[7]),
        ]
        axes.append(Axis(method, a, np.asarray(fx, dtype=np.float32)))
    return Choice((rows[ii]["id"], rows[jj]["id"]), (ii, jj), axes, anchored)


@lru_cache(maxsize=2)
def registered(raw, parent_raw):
    card = json.loads(raw)
    if (
        card["version"] != VERSION
        or card["parent"] != pair_model.sha(parent_raw)
        or card["model"] != pair_model.sha(Path(__file__).read_bytes())
        or card["features"] != list(AXIS_FEATURES)
    ):
        raise ValueError("Single-axis release differs from validation")
    weights = REGISTRATION.with_name(card["weightsFile"]).read_bytes()
    if pair_model.sha(weights) != card["weights"]:
        raise ValueError("Single-axis weights changed")
    with np.load(io.BytesIO(weights), allow_pickle=False) as w:
        return card, dict(w)


def forest_score(x, forest, binary):
    if binary:
        return pair_model.valley_branches.probabilities(x, forest)
    return pair_model.valley_branches.tree_scores(x, forest)


def forests(weights):
    return {
        name: {k[len(name) + 1 :]: v for k, v in weights.items() if k.startswith(name + "_")}
        for name in ("safe", "quality")
    }
