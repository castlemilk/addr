"""Arbitrate an unsupported interior ridge crossbar using native pixels and roof topology."""

import hashlib
import json
from functools import cached_property, lru_cache
from itertools import combinations

import numpy as np
from scipy.special import expit
from shapely.geometry import LineString, Point

from . import fold_retrace
from . import roof_line_continuity as parent

REGISTRATION = parent.REGISTRATION.with_name("direct-roof-crossings-v12-1.json")
VERSION = "direct-roof-continuity-v12.1"
AXIS = (
    "length_m",
    "min_eave_m",
    "eave_ends",
    "connected_ends",
    "weaker_arm",
    "stronger_arm",
    "median_axis",
    "weaker_contrast",
    "stronger_contrast",
    "corroborated_arm",
)
FEATURES = tuple(f"{who}_{name}" for who in ("bar", "other") for name in AXIS) + (
    "relative_length",
    "weak_arm_difference",
    "strong_arm_difference",
    "axis_difference",
)
WEAK, STRONG, MEDIAN = (AXIS.index(k) for k in ("weaker_arm", "stronger_arm", "median_axis"))


class Aerial(parent.Aerial):
    def __init__(self, photo, roof, g):
        super().__init__(photo, roof, g)
        self.photo = photo

    @cached_property
    def observed(self):
        return fold_retrace.extract(self.photo, self.roof, self.g)[0]


def corroboration(p, q, paths, g):
    """Maximum fraction of one arm independently traced along a near-collinear image seam."""
    if not len(paths):
        return 0.0
    segments = np.asarray(paths) * g
    delta = segments[:, 1] - segments[:, 0]
    length = np.linalg.norm(delta, axis=1)
    unit = delta / np.maximum(length[:, None], 1e-8)
    u, _ = parent.unit(p)
    aligned = abs(unit @ u) >= np.cos(np.deg2rad(10))
    if not aligned.any():
        return 0.0
    origin = segments[aligned, 0]
    unit = unit[aligned]
    length = length[aligned]
    best = 0.0
    for end in p:
        arm = np.linalg.norm(end - q) * g
        count = max(3, int(np.ceil(arm / 0.13)))
        xy = (end + ((np.arange(count) + 0.5) / count)[:, None] * (q - end)) * g
        offset = xy[:, None, :] - origin
        at = np.einsum("nmi,mi->nm", offset, unit)
        distance = abs(offset[:, :, 0] * unit[:, 1] - offset[:, :, 1] * unit[:, 0])
        matches = ((at >= 0) & (at <= length) & (distance <= 0.50)).any(axis=1)
        fraction = float(matches.mean())
        if arm * fraction >= 0.45:
            best = max(best, fraction)
    return best


def interior_cross(a, b, g):
    """Return an interior X in native pixels, excluding endpoint meetings and near misses."""
    u, la = parent.unit(a)
    v, lb = parent.unit(b)
    if min(la, lb) * g < 1.5 or abs(u @ v) > 0.6:
        return None
    normal = parent.perpendicular(v)
    at = ((b[0] - a[0]) @ normal) / (u @ normal)
    q = a[0] + at * u
    bt = (q - b[0]) @ v
    if any(
        min(t, length - t) * g <= max(0.55, 2.2 * g, 0.09 * length * g)
        for t, length in ((at, la), (bt, lb))
    ):
        return None
    return q


def observations(frame, row, other, point, rows, w):
    """Measure evidence on each arm away from the crossing and its bright central pixels."""
    p = np.asarray(row["points"], float)
    obs = frame.trace(p)
    if obs is None:
        return None
    t, pixels, axis, length = obs
    x = parent.measurements(t, pixels, 0, length, "ridge")
    optical = parent.score(x, w, 0)
    contrast = x[:, parent.FEATURES.index("optical_support")]
    at = (point - p[0]) @ axis * frame.g
    strengths, contrasts = [], []
    for lo, hi in ((0.0, at), (at, length)):
        # Normalized stations keep short arms measurable without including the crossing.
        stations = lo + (hi - lo) * np.array([0.2, 0.35, 0.5, 0.65, 0.8])
        strengths.append(float(np.median(np.interp(stations, t, optical))))
        contrasts.append(float(np.median(np.interp(stations, t, contrast))))
    limits = [Point(q).distance(frame.roof.boundary) * frame.g for q in p]
    eave = np.array(limits) <= max(0.40, 2 * frame.g)
    attached = eave.copy()
    for neighbor in rows:
        if neighbor["id"] in (row["id"], other["id"]):
            continue
        points = np.asarray(neighbor["points"], float)
        if len(points) != 2 or abs(parent.unit(points)[0] @ axis) > 0.95:
            continue
        segment = LineString(points)
        attached |= np.array(
            [segment.distance(Point(q)) * frame.g <= max(0.38, 2 * frame.g) for q in p]
        )
    peers = [
        r["points"]
        for r in rows
        if r["id"] not in (row["id"], other["id"]) and len(r["points"]) == 2
    ]
    evidence = np.concatenate((frame.observed, np.asarray(peers, float).reshape(-1, 2, 2)))
    return np.array(
        [
            length,
            min(limits),
            sum(eave),
            sum(attached),
            *sorted(strengths),
            np.median(optical[(t >= 0) & (t <= length)]),
            *sorted(contrasts),
            corroboration(p, point, evidence, frame.g),
        ]
    )


def pair_vector(a, b):
    return np.r_[a, b, a[0] / b[0], a[WEAK] - b[WEAK], a[STRONG] - b[STRONG], a[MEDIAN] - b[MEDIAN]]


def crossing_candidates(layer, g):
    ridges = [r for r in layer["lines"] if r["kind"] == "ridge" and len(r["points"]) == 2]
    for one, two in combinations(ridges, 2):
        q = interior_cross(np.asarray(one["points"], float), np.asarray(two["points"], float), g)
        if q is not None and not any(
            np.linalg.norm(np.asarray(node["point"]) - q) * g <= max(0.55, 2 * g)
            for node in layer.get("apexes", [])
        ):
            yield one, two, q


def interactions(frame, layer, w, pairs=None):
    if not frame.usable:
        return []
    result = []
    for one, two, q in crossing_candidates(layer, frame.g) if pairs is None else pairs:
        first = observations(frame, one, two, q, layer["lines"], w)
        second = observations(frame, two, one, q, layer["lines"], w)
        if first is not None and second is not None:
            result.append((one, two, q, first, second))
    return result


def decisions(pairs, card):
    candidates = []
    for first, second, q, x, y in pairs:
        for bar, backbone, a, b in ((first, second, x, y), (second, first, y, x)):
            # Keep an eave-to-junction ridge or a ridge connected at both ends.
            if (
                a[1] < 0.75
                or a[2] > 0
                or a[3] > 1
                or b[3] < 2
                or a[0] > 0.95 * b[0]
                or a[-1] >= 0.15
            ):
                continue
            # One clearly supported arm can be a real T with an over-traced end.
            if a[STRONG] > card["maxArm"] or a[MEDIAN] + card["margin"] >= b[MEDIAN]:
                continue
            score = float(expit(pair_vector(a, b) @ card["weights"] + card["bias"]))
            if score >= card["threshold"]:
                candidates.append((score, bar, backbone, q))
    removed = {}
    protected = set()
    for score, bar, backbone, q in sorted(
        candidates, key=lambda v: (-v[0], v[1]["id"], v[2]["id"])
    ):
        if bar["id"] in protected or bar["id"] in removed or backbone["id"] in removed:
            continue
        removed[bar["id"]] = dict(
            line=bar["id"],
            kept=backbone["id"],
            point=q.round(4).tolist(),
            score=round(score, 6),
            reason="unsupported_interior_crossbar",
        )
        protected.add(backbone["id"])
    return removed


def apply_layer(frame, layer, w, card, pairs):
    dropped = decisions(interactions(frame, layer, w, pairs), card)
    if not dropped:
        return layer
    return {
        **layer,
        "lines": [r for r in layer["lines"] if r["id"] not in dropped],
        "crossingChecks": list(dropped.values()),
    }


def checkpoint(card):
    params = {key: card[key] for key in ("weights", "bias", "maxArm", "margin", "threshold")}
    return hashlib.sha256(
        json.dumps(params, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@lru_cache(maxsize=2)
def registered(raw, parent_raw):
    card = json.loads(raw)
    if (
        card["version"] != VERSION
        or card["features"] != list(FEATURES)
        or card["parentRegistrationSha256"] != hashlib.sha256(parent_raw).hexdigest()
        or card["checkpointSha256"] != checkpoint(card)
        or not (
            0 <= card["threshold"] <= 1 and 0 <= card["maxArm"] <= 1 and 0 <= card["margin"] <= 1
        )
        or np.shape(card["weights"]) != (len(FEATURES),)
        or not np.isfinite([*card["weights"], card["bias"]]).all()
    ):
        raise ValueError("Ridge-crossing weights or parent model differ from registration")
    return card


def drawing(photo, roof, g, base, card, weights):
    auto, review = base, base["reviewCrests"]
    if roof.geom_type == "Polygon" and roof.is_valid and not roof.is_empty:
        auto_pairs = list(crossing_candidates(auto, g))
        review_pairs = list(crossing_candidates(review, g))
        if auto_pairs or review_pairs:
            frame = Aerial(photo, roof, g)
            auto = apply_layer(frame, auto, weights, card, auto_pairs)
            review = apply_layer(frame, review, weights, card, review_pairs)
    return {
        **auto,
        "version": VERSION,
        "checkpointSha256": card["checkpointSha256"],
        "reviewCrests": review,
    }


def predict(photo, roof, g):
    parent_raw = parent.REGISTRATION.read_bytes()
    card = registered(REGISTRATION.read_bytes(), parent_raw)
    _, w = parent.registered(parent_raw)
    return drawing(photo, roof, g, parent.predict(photo, roof, g), card, w)
