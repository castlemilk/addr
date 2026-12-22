"""Choose between two measured roof folds that occupy the same strip of the aerial."""

import hashlib
import io
import json
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from . import fold_retrace, valley_branches
from . import roof_line_continuity as continuity
from . import roof_valley_recovery as parent

VERSION = "distinct-roof-folds-v15"
REGISTRATION = parent.REGISTRATION.with_name("parallel-folds-v15.json")
KINDS = continuity.KINDS
SOURCES = {
    "directRoofCrests",
    "editedRoofCrestWeights",
    "learnedWingRidge",
    "throughRidge",
    "directValleyNet",
    "opticalValleyNet",
    "opticalValleyAlignment",
    "roofValleyRecovery",
    "pairedRidgeReturns",
}
FEATURES = (
    *continuity.PAIR_FEATURES,
    "winner_full_native",
    "rival_full_native",
    "full_native_margin",
    "winner_junctions",
    "rival_junctions",
    "rival_ridge",
    "rival_hip",
    "rival_valley",
    "shared_wing_stations",
    "winner_centre_offset",
    "rival_centre_offset",
    "shared_width_m",
    "rival_independent_termination",
)


class Aerial(continuity.Aerial):
    def __init__(self, photo, roof, g):
        super().__init__(photo, roof, g)
        self.photo = photo

    @cached_property
    def seams(self):
        return fold_retrace.extract(self.photo, self.roof, self.g)[0]

    @cached_property
    def perimeter_edges(self):
        rings = [np.asarray(r.coords) for r in (self.roof.exterior, *self.roof.interiors)]
        start = np.concatenate([r[:-1] for r in rings])
        edge = np.concatenate([np.diff(r, axis=0) for r in rings])
        return start, edge


@dataclass
class Pair:
    indices: tuple
    features: np.ndarray
    eligible: tuple
    point: list
    gap: float
    tail_support: tuple = (0.0, 0.0)


def eligible(frame, rival, winner, native_tail, nodes, other, fraction):
    if rival.get("source") not in SOURCES or fraction < 0.55:
        return False
    p = np.asarray(rival["points"])
    u, length = continuity.unit(p)
    at = np.sort((np.asarray(winner["points"]) - p[0]) @ u)
    # An offset ray can have its own photographed or connected continuation outside
    # the common interval. Do not erase it simply because its middle overlaps.
    for end, tip, extent in ((0, p[0], at[0]), (1, p[1], length - at[1])):
        if extent * frame.g >= 1.0:
            if (
                extent * frame.g > 2.5
                or native_tail[end] >= 0.42
                or continuity.known_junction(tip, rival["id"], u, other, nodes, frame.g)
            ):
                return False
    return True


def wing_section(frame, band):
    """Measure both hypotheses between the same two longitudinal eaves at five positions."""
    if frame.roof.geom_type != "Polygon" or frame.roof.is_empty:
        return [0, 0, 0, 0]
    left, right, normal = band
    axis = continuity.perpendicular(normal)
    start, edge = frame.perimeter_edges
    along = edge @ axis
    alignment = np.abs(along) / np.maximum(np.linalg.norm(edge, axis=1), 1e-8)
    stations = []
    for a, b in zip(left, right, strict=True):
        middle = (a + b) / 2
        cross = (start - middle) @ axis
        t = np.divide(-cross, along, where=np.abs(along) > 1e-8, out=np.zeros_like(cross))
        hits = (np.abs(along) > 1e-8) & (t >= 0) & (t < 1)
        distance = (start + edge * t[:, None] - middle) @ normal
        low = hits & (distance < 0)
        high = hits & (distance > 0)
        if not low.any() or not high.any():
            continue
        i = np.argmax(np.where(low, distance, -np.inf))
        j = np.argmin(np.where(high, distance, np.inf))
        width = distance[j] - distance[i]
        offsets = (np.array([(p - middle) @ normal for p in (a, b)]) - distance[i]) / width
        if (
            min(alignment[i], alignment[j]) >= 0.90
            and 2.4 <= width * frame.g <= 18
            and offsets.min() > 0.20
            and offsets.max() < 0.80
            and np.ptp(offsets) < 0.25
        ):
            stations.append([width * frame.g, *abs(offsets - 0.5)])
    if not stations:
        return [0, 0, 0, 0]
    width, first, second = np.median(stations, axis=0)
    return [len(stations) / len(left), first, second, width]


def anchored_end(row, other, g):
    # Two independent oblique branches terminating at either end support a distinct wing.
    for q in np.asarray(row["points"]):
        directions = []
        for r in other:
            p = np.asarray(r["points"])
            d = np.linalg.norm(p - q, axis=1)
            if min(d) * g > 0.38:
                continue
            u, _ = continuity.unit(p)
            if all(abs(u @ v) < 0.91 for v in directions):
                directions.append(u)
                if len(directions) >= 2:
                    return True
    return False


def evidence(frame, layer, i, j, band):
    rows = layer["lines"]
    r = [rows[i], rows[j]]
    other = [v for n, v in enumerate(rows) if n not in (i, j)]
    same = r[0]["kind"] == r[1]["kind"]
    if continuity.separated(frame, band, other, r[0]["kind"] if same else None):
        return None
    lines = np.array([v["points"] for v in r], dtype=float)
    nodes = [p["point"] for p in layer.get("apexes", [])]
    probes = [b[[0, -1]] for b in band[:2]] + list(lines)
    degrees = []
    for k, p in enumerate(lines):
        axis, length = continuity.unit(p)
        ends = np.clip(np.sort((lines[1 - k] - p[0]) @ axis), 0, length)
        probes.extend(
            (
                np.array([p[0], p[0] + axis * max(ends[0], 1e-5)]),
                np.array([p[0] + axis * min(ends[1], length - 1e-5), p[1]]),
            )
        )
        degrees.append(
            sum(continuity.known_junction(q, r[k]["id"], axis, other, nodes, frame.g) for q in p)
        )
    native = valley_branches._alignment(np.asarray(probes), frame.seams, frame.g)
    wing = wing_section(frame, band) if same and r[0]["kind"] == "ridge" else [0, 0, 0, 0]
    terminals = [anchored_end(row, other, frame.g) for row in r] if wing[0] else [False, False]
    features, allowed = [], []
    for k, t in ((0, 1), (1, 0)):
        directed = band if not k else (band[1], band[0], -band[2])
        x = continuity.pair_inputs(frame, r[k], r[t], directed, native[k], native[t])
        features.append(
            np.r_[
                x,
                native[2 + k],
                native[2 + t],
                native[2 + k] - native[2 + t],
                degrees[k],
                degrees[t],
                [r[t]["kind"] == kind for kind in KINDS],
                wing[0],
                wing[1 + k],
                wing[1 + t],
                wing[3],
                terminals[t],
            ]
        )
        allowed.append(
            eligible(frame, r[t], r[k], native[4 + 2 * t : 6 + 2 * t], nodes, other, x[8])
        )
    return Pair(
        (i, j),
        np.asarray(features, np.float32),
        tuple(allowed),
        ((band[0][2] + band[1][2]) / 2).round(4).tolist(),
        round(float(np.abs((band[0] - band[1]) @ band[2]).mean() * frame.g), 3),
        tuple(float(max(native[4 + 2 * k : 6 + 2 * k])) for k in (0, 1)),
    )


def bands(layer, g):
    rows = layer["lines"]
    for i, j in combinations((k for k, v in enumerate(rows) if v["kind"] in KINDS), 2):
        band = continuity.overlap(np.asarray(rows[i]["points"]), np.asarray(rows[j]["points"]), g)
        if band is not None:
            yield i, j, band


def inspect(layer, frame):
    return [
        p for i, j, b in bands(layer, frame.g) if (p := evidence(frame, layer, i, j, b)) is not None
    ]


def rate(pairs, weights):
    if not pairs:
        return []
    return valley_branches.probabilities(
        np.concatenate([p.features for p in pairs]), weights
    ).reshape(-1, 2)


def category(rows, i, j):
    return rows[i]["kind"] if rows[i]["kind"] == rows[j]["kind"] else "mixed"


def connected_wings(rows, pairs):
    """Find independent through-ridge and wing-centre proposals on intersecting wings."""
    candidates = []
    for pair in pairs:
        i, j = pair.indices
        if category(rows, i, j) != "ridge":
            continue
        for k, (long, short) in enumerate(((i, j), (j, i))):
            x = pair.features[k]
            if not (
                pair.eligible[k]
                and rows[short].get("source") == "learnedWingRidge"
                and x[8] >= 0.92
                and x[7] <= 0.88
                and np.expm1(x[6]) >= 3.6
                and x[-5] >= 0.60
                and max(x[:2]) < 0.35
                and min(x[-4], x[-3]) <= 0.09
                and abs(x[-4] - x[-3]) >= 0.09
            ):
                continue
            axis, length = continuity.unit(np.asarray(rows[long]["points"]))
            candidates.append((long, short, pair, k, axis, np.expm1(x[5]) / length))
    decisions = {}
    for long, short, pair, k, axis, g in candidates:
        for cross, tip, *_ in candidates:
            if len({long, short, cross, tip}) != 4:
                continue
            end = np.asarray(rows[tip]["points"])
            tangent, _ = continuity.unit(end)
            if abs(axis @ tangent) > 0.5:
                continue
            main = np.asarray(rows[long]["points"])
            wing = np.asarray(rows[short]["points"])
            joins = [None] if np.linalg.norm(wing[:, None] - end, axis=2).min() * g <= 0.5 else []
            for ix, row in enumerate(rows):
                if ix in (long, short, tip, cross) or row["kind"] != "ridge":
                    continue
                p = np.asarray(row["points"])
                a = np.linalg.norm(wing[:, None] - p, axis=2).min(axis=0) * g
                b = np.linalg.norm(end[:, None] - p, axis=2).min(axis=0) * g
                if min(max(a[0], b[1]), max(a[1], b[0])) <= 0.5:
                    joins.append(ix)
            x = pair.features[k]
            for bridge in joins:
                if x[-4] < x[-3]:
                    decisions[long, short] = () if bridge is None else (bridge,)
                    break
                if bridge is None or pair.tail_support[k] >= 0.30:
                    continue
                p = np.asarray(rows[bridge]["points"])
                if abs(continuity.unit(p)[0] @ axis) < 0.975:
                    continue
                # A connected pair of ridge segments accounts for the shorter wing and
                # its continuation. The competing through-line overshoots their junction
                # with the transverse ridge, reaching out onto the other roof face.
                span = np.sort((np.concatenate((wing, p)) - main[0]) @ axis) * g
                length = np.linalg.norm(main[1] - main[0]) * g
                uncovered = max(0.0, span[0]) + max(0.0, length - span[-1])
                boundary = np.asarray(rows[cross]["points"])
                cross_axis, cross_len = continuity.unit(boundary)
                det = axis[0] * cross_axis[1] - axis[1] * cross_axis[0]
                if abs(det) < 0.6:
                    continue
                offset = boundary[0] - main[0]
                at = (offset[0] * cross_axis[1] - offset[1] * cross_axis[0]) / det
                across = (offset[0] * axis[1] - offset[1] * axis[0]) / det
                if (
                    uncovered <= min(4.5, 0.18 * length)
                    and 0 < across < cross_len
                    and 0.8 < at * g < length - 0.8
                    and min(abs(at * g - span[0]), abs(at * g - span[-1])) <= 1.8
                ):
                    decisions[short, long] = (bridge,)
                    break
    return decisions


def resolve(layer, pairs, probabilities, policy):
    rows = layer["lines"]
    options = []
    joined = connected_wings(rows, pairs) if policy["ridge"]["wing"] == "joined" else {}
    for pair, prob in zip(pairs, probabilities, strict=True):
        i, j = pair.indices
        group = category(rows, i, j)
        rule = policy[group]
        for k, (winner, rival) in enumerate(((i, j), (j, i))):
            connected = (winner, rival) in joined
            if rows[rival].get("source") not in SOURCES or (not pair.eligible[k] and not connected):
                continue
            on, off = pair.features[k, :2]
            direct = (
                (
                    rule["native"] == "clear"
                    or (
                        rule["native"] == "corroborated"
                        and rows[winner].get("source")
                        in {"roofValleyRecovery", "opticalValleyAlignment"}
                        and rows[winner].get("score", 0) >= 0.90
                        and pair.features[k, len(continuity.PAIR_FEATURES)] >= 0.60
                    )
                )
                and group != "mixed"
                and on >= 0.65
                and off <= 0.30
                and on - off >= 0.40
            )
            learned = prob[k] >= rule["probability"] and prob[k] - prob[1 - k] >= rule["margin"]
            x = pair.features[k]
            # A secondary ridge nested within a long, uninterrupted wing is an alternative
            # to the through-ridge when neither the pixels nor its tips establish a second crest.
            wing = (
                rule["wing"] == "single"
                and group == "ridge"
                and x[-5] >= 0.60
                and x[-1] == 0
                and x[8] >= 0.92
                and x[7] <= 0.88
                and np.expm1(x[6]) >= 3.6
                and max(on, off) < 0.35
                and min(x[-4], x[-3]) <= 0.16
                and rows[rival].get("source") == "learnedWingRidge"
            )
            wing = wing or connected
            if direct or learned or wing:
                priority = (
                    2 if direct else int(wing),
                    float(on - off)
                    if direct
                    else float(x[8] - x[7])
                    if wing
                    else float(prob[k] - prob[1 - k]),
                    float(prob[k]),
                )
                options.append(
                    (
                        priority,
                        rows[winner]["id"],
                        rows[rival]["id"],
                        winner,
                        rival,
                        pair,
                        k,
                        "native seam"
                        if direct
                        else "joined wing centres"
                        if connected
                        else "shared wing"
                        if wing
                        else "learned pair",
                        joined.get((winner, rival), ()),
                    )
                )
    kept, removed, decisions = set(), set(), []
    for priority, wid, rid, winner, rival, p, k, basis, supporting in sorted(
        options, key=lambda v: (-v[0][0], -v[0][1], -v[0][2], v[1], v[2])
    ):
        if (
            winner in removed
            or rival in removed
            or rival in kept
            or removed.intersection(supporting)
        ):
            continue
        kept.update((winner, *supporting))
        removed.add(rival)
        decisions.append(
            dict(
                kept=wid,
                withdrawn=rid,
                keptKind=rows[winner]["kind"],
                withdrawnKind=rows[rival]["kind"],
                gapM=p.gap,
                point=p.point,
                nativeSupport=p.features[k, :2].round(4).astype(float).tolist(),
                probability=round(priority[2], 5),
                evidence=basis,
            )
        )
    pending = [
        dict(
            lines=[rows[i]["id"], rows[j]["id"]],
            kinds=[rows[i]["kind"], rows[j]["kind"]],
            point=p.point,
            gapM=p.gap,
        )
        for p in pairs
        for i, j in [p.indices]
        if i not in removed and j not in removed
    ]
    return {
        **layer,
        "lines": [r for i, r in enumerate(rows) if i not in removed],
        "parallelResolutions": decisions,
        "parallelChecks": pending,
    }


def sha(data):
    return hashlib.sha256(data).hexdigest()


def evidence_hashes():
    return {
        m.__name__.rsplit(".", 1)[-1]: sha(Path(m.__file__).read_bytes())
        for m in (continuity, fold_retrace, valley_branches)
    }


@lru_cache(maxsize=2)
def registered(raw, parent_raw):
    card = json.loads(raw)
    if (
        card["version"] != VERSION
        or card["parent"] != sha(parent_raw)
        or card["model"] != sha(Path(__file__).read_bytes())
        or card["features"] != list(FEATURES)
        or card["evidence"] != evidence_hashes()
    ):
        raise ValueError("The parallel-fold verifier differs from its calibration")
    if any(
        not (
            0 <= rule["probability"] <= 1.01
            and 0 <= rule["margin"] <= 1
            and rule["native"] in {"off", "clear", "corroborated"}
            and rule["wing"] in {"off", "single", "joined"}
        )
        for kind in (*KINDS, "mixed")
        for rule in [card["policy"][kind]]
    ):
        raise ValueError("Invalid parallel-fold operating point")
    weights = REGISTRATION.with_name(card["weightsFile"]).read_bytes()
    if sha(weights) != card["weights"]:
        raise ValueError("Unexpected parallel-fold weights")
    with np.load(io.BytesIO(weights), allow_pickle=False) as z:
        return card, dict(z)


def refine(photo, roof, g, before, card, weights):
    frame = None
    layers = []
    for layer in (before, before["reviewCrests"]):
        pairs = []
        if roof.geom_type == "Polygon" and roof.is_valid and not roof.is_empty:
            for i, j, b in bands(layer, g):
                if frame is None:
                    frame = Aerial(photo, roof, g)
                p = evidence(frame, layer, i, j, b)
                if p is not None:
                    pairs.append(p)
        layers.append(resolve(layer, pairs, rate(pairs, weights), card["policy"]))
    return {
        **layers[0],
        "version": VERSION,
        "checkpointSha256": sha(REGISTRATION.read_bytes()),
        "reviewCrests": layers[1],
    }


def predict(photo, roof, g):
    card, weights = registered(REGISTRATION.read_bytes(), parent.REGISTRATION.read_bytes())
    return refine(photo, roof, g, parent.predict(photo, roof, g), card, weights)
