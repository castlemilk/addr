"""Verify competing fold axes against both their photographed span and physical endpoints."""

import io
import json
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
from shapely.geometry import Point

from . import roof_parallel_folds as previous

VERSION = "endpoint-verified-folds-v16"
REGISTRATION = previous.REGISTRATION.with_name("fold-pairs-v16.json")
LINE_FEATURES = (
    "centred_fraction",
    "spine_strength",
    "relative_spine",
    "face_agreement",
    "weak_quarter",
    "best_corner",
    "other_corner",
    "best_termination",
    "other_termination",
    "eave_near",
    "eave_far",
)
FEATURES = (
    *previous.FEATURES,
    *(tag + "_" + f for tag in ("kept", "other", "difference") for f in LINE_FEATURES),
    "other_unique_corner",
    "other_unique_termination",
    "keeper_unique_corner",
    "keeper_unique_termination",
)
POLICY = {
    k: dict(probability=0.01, margin=0.001, native="off", wing="off")
    for k in (*previous.KINDS, "mixed")
}


class Aerial(previous.Aerial):
    @cached_property
    def corners(self):
        xy = []
        kind = []
        if self.roof.geom_type == "Polygon" and not self.roof.is_empty:
            roof = self.roof.simplify(0.18 / self.g, preserve_topology=True)
            for outer, ring in enumerate((roof.exterior, *roof.interiors)):
                p = np.asarray(ring.coords)[:-1]
                incoming = p - np.roll(p, 1, axis=0)
                outgoing = np.roll(p, -1, axis=0) - p
                length_a = np.linalg.norm(incoming, axis=1)
                length_b = np.linalg.norm(outgoing, axis=1)
                turn = (
                    incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
                ) / np.maximum(length_a * length_b, 1e-8)
                if bool(ring.is_ccw) == bool(outer):
                    turn = -turn
                good = (np.minimum(length_a, length_b) * self.g >= 0.4) & (abs(turn) >= 0.4)
                xy.extend(p[good])
                kind.extend(np.sign(turn[good]))
        return np.asarray(xy).reshape(-1, 2), np.asarray(kind)

    @cached_property
    def transverse(self):
        p = np.asarray(self.seams).reshape(-1, 2, 2)
        axis = p[:, 1] - p[:, 0]
        length = np.linalg.norm(axis, axis=1)
        ok = length * self.g >= 1.25
        return p[ok], axis[ok] / np.maximum(length[ok, None], 1e-8), length[ok]


def distances(points, segments, unit, length):
    delta = points[None] - segments[:, :1]
    along = np.clip(np.einsum("ijk,ik->ij", delta, unit), 0, length[:, None])
    return np.linalg.norm(delta - along[:, :, None] * unit[:, None], axis=2)


def profile(frame, p):
    axis, _ = previous.continuity.unit(p)
    normal = previous.continuity.perpendicular(axis)
    stations = p[0] + np.linspace(0.06, 0.94, 13)[:, None] * (p[1] - p[0])
    offsets = np.arange(-8, 9) * max(0.16, frame.g)
    v = frame.pixels(stations, normal, offsets)
    # Compare the candidate with neighbouring parallel pixels at every station.
    # A ridge cap can be a bright stripe; different roof planes can also form a step.
    step = v[:, 4:] - v[:, :-4]
    cap = v[:, 2:-2] - (v[:, 4:] + v[:, :-4]) / 2
    response = abs(step) + 1.6 * abs(cap)
    mid = response.shape[1] // 2
    centre = response[:, mid - 1 : mid + 2].max(1)
    outside = np.maximum(response[:, : mid - 2].max(1), response[:, mid + 3 :].max(1))
    ratio = centre / (outside + 0.018)
    same = abs(step[:, mid].mean()) / (abs(step[:, mid]).mean() + 0.010)
    sets = np.array_split(centre, 4)
    return [
        np.mean(centre > outside + 0.008),
        np.median(centre),
        np.median(np.clip(ratio, 0, 4)),
        same,
        min(float(np.median(q)) for q in sets),
    ]


def tips(frame, p, kind):
    axis, _ = previous.continuity.unit(p)
    xy, shape = frame.corners
    vertices = xy[shape == (-1 if kind == "valley" else 1)] if kind != "ridge" else np.empty((0, 2))
    corner = np.zeros(2)
    if len(vertices):
        d = np.linalg.norm(vertices[:, None] - p, axis=2).min(0) * frame.g
        corner = np.exp(-d / 0.50)
    segs, units, length = frame.transverse
    anchor = np.zeros(2)
    if len(segs):
        angle = np.abs(units @ axis)
        valid = angle < 0.88
        if valid.any():
            d = distances(p, segs[valid], units[valid], length[valid]) * frame.g
            quality = np.exp(-d / 0.48) * np.sqrt(1 - angle[valid, None] ** 2)
            anchor = np.max(quality, axis=0)
    edge = np.array([frame.roof.boundary.distance(Point(q)) * frame.g for q in p])
    return corner, anchor, edge


@dataclass
class Span:
    p: np.ndarray
    values: np.ndarray
    corner: np.ndarray
    terminal: np.ndarray

    def unique(self, other, g):
        u, length = previous.continuity.unit(other.p)
        d = distances(self.p, other.p[None], u[None], np.array([length]))[0] * g
        # An endpoint is protected only to the extent the other line fails to cover its position.
        apart = np.clip((d - 0.35) / 0.65, 0, 1)
        return [np.max(apart * self.corner), np.max(apart * self.terminal)]


def span(frame, row):
    p = np.asarray(row["points"], float)
    key = (row["kind"], p.tobytes())
    if key not in frame.pair_cache:
        corner, terminal, edge = tips(frame, p, row["kind"])
        values = np.r_[
            profile(frame, p),
            np.sort(corner)[::-1],
            np.sort(terminal)[::-1],
            np.log1p(np.sort(edge)),
        ]
        frame.pair_cache[key] = Span(p, values, corner, terminal)
    return frame.pair_cache[key]


def features(frame, layer, pair):
    a, b = [span(frame, layer["lines"][i]) for i in pair.indices]
    u, v = a.unique(b, frame.g), b.unique(a, frame.g)
    return np.array(
        [
            np.r_[pair.features[0], a.values, b.values, a.values - b.values, v, u],
            np.r_[pair.features[1], b.values, a.values, b.values - a.values, u, v],
        ],
        np.float32,
    )


def infer(rated, weights):
    if not rated:
        return np.empty((0, 2))
    return previous.valley_branches.probabilities(np.concatenate(rated), weights).reshape(-1, 2)


def policy_choice(x, prob, opponent, rule, existing):
    # The competing candidate alone reaches a convincing inside corner or oblique seam.
    # Preserve it for review even when its middle has weaker contrast.
    if max(x[-4], x[-3]) >= rule["tipVeto"]:
        return False
    start = len(previous.FEATURES)
    keep = x[start : start + len(LINE_FEATURES)]
    rival = x[start + len(LINE_FEATURES) : start + 2 * len(LINE_FEATURES)]
    # A large dark/light step can be a wall or a roof accessory. Seek evidence
    # along the axis or a geometrically supported ending independent of its peak intensity.
    along = keep[0] >= 0.38 and keep[2] >= 1.12 and keep[4] >= 0.012 and keep[0] - rival[0] >= 0.10
    endpoint = max(x[-2:]) >= 0.32 or (keep[6] >= 0.36 and keep[6] > rival[6] + 0.12)
    # A single cap can diverge from a shorter axis drawn from almost the same end.
    # Require the face boundary to persist across the entire candidate and either two
    # oblique terminations or a strong divergence of the native cross-sections.
    supported_ends = keep[7] >= 0.38 and keep[8] >= 0.28 and keep[8] >= rival[8] + 0.10
    diverging = x[10] >= 0.38 and keep[0] - rival[0] >= 0.50 and keep[4] > rival[4] + 0.065
    measured = (
        rule.get("spanProof", False)
        and (x[22:25] == x[30:33]).all()
        and keep[0] >= 0.65
        and keep[0] >= rival[0] + 0.20
        and keep[2] >= max(1.20, rival[2] + 0.30)
        and keep[3] >= 0.74
        and keep[4] >= 0.04
        and (supported_ends or diverging)
        and prob >= 0.14
        and prob >= opponent + 0.10
    )
    threshold = rule["confirm"] if existing else rule["add"]
    learned = prob >= threshold and prob - opponent >= rule["margin"]
    return bool(measured or (learned and (along or endpoint or not rule["corroborate"])))


def decide(layer, pairs, v15, scores, signals, policy):
    rows = layer["lines"]
    baseline = v15["parallelResolutions"]
    old = {(d["kept"], d["withdrawn"]): d for d in baseline}
    fixed = [d for d in baseline if d["evidence"] == "joined wing centres"]
    forced_keep = {d["kept"] for d in fixed}
    forced_drop = {d["withdrawn"] for d in fixed}
    if fixed:
        for (win, lose), supports in previous.connected_wings(rows, pairs).items():
            if (rows[win]["id"], rows[lose]["id"]) in old and rows[lose]["id"] in forced_drop:
                forced_keep.update(rows[i]["id"] for i in supports)
    options = []
    confidence = []
    provenance = {}
    for pair, pred, xx in zip(pairs, scores, signals, strict=True):
        eligible = []
        i, j = pair.indices
        group = previous.category(rows, i, j)
        for k, (a, b) in enumerate(((i, j), (j, i))):
            ids = (rows[a]["id"], rows[b]["id"])
            allowed = (
                pair.eligible[k]
                and not forced_drop.intersection(ids)
                and ids[1] not in forced_keep
                and policy_choice(xx[k], pred[k], pred[1 - k], policy[group], ids in old)
            )
            eligible.append(allowed)
            if allowed:
                provenance[ids] = dict(
                    evidence="endpoint and span verifier",
                    existingV15=ids in old,
                    probability=round(float(pred[k]), 5),
                    competingEndpoint=round(float(max(xx[k, -4:-2])), 4),
                )
        options.append(replace(pair, eligible=tuple(eligible)))
        confidence.append(np.where(eligible, pred, 0.0))
    selected = previous.resolve(layer, options, confidence, POLICY)
    decisions = [
        *fixed,
        *({**d, **provenance[d["kept"], d["withdrawn"]]} for d in selected["parallelResolutions"]),
    ]
    removed = {r["withdrawn"] for r in decisions}
    return {
        **layer,
        "lines": [r for r in rows if r["id"] not in removed],
        "parallelResolutions": decisions,
        "parallelChecks": [
            p for p in selected["parallelChecks"] if not removed.intersection(p["lines"])
        ],
    }


def refine(photo, roof, g, prior, policy, weights, parent_release=None):
    oldcard, oldweights = parent_release or previous.registered(
        previous.REGISTRATION.read_bytes(), previous.parent.REGISTRATION.read_bytes()
    )
    frame = None
    output = []
    for layer in (prior, prior["reviewCrests"]):
        pairs = []
        signals = []
        if roof.geom_type == "Polygon" and roof.is_valid and not roof.is_empty:
            for i, j, b in previous.bands(layer, g):
                if frame is None:
                    frame = Aerial(photo, roof, g)
                obs = previous.evidence(frame, layer, i, j, b)
                if obs is not None:
                    pairs.append(obs)
                    signals.append(features(frame, layer, obs))
        v15 = previous.resolve(layer, pairs, previous.rate(pairs, oldweights), oldcard["policy"])
        output.append(decide(layer, pairs, v15, infer(signals, weights), signals, policy))
    return {
        **output[0],
        "reviewCrests": output[1],
        "version": VERSION,
        "checkpointSha256": previous.sha(REGISTRATION.read_bytes()),
    }


@lru_cache(maxsize=2)
def registered(raw, parent_raw):
    card = json.loads(raw)
    if (
        card["version"] != VERSION
        or card["model"] != previous.sha(Path(__file__).read_bytes())
        or card["parent"] != previous.sha(parent_raw)
        or card["features"] != list(FEATURES)
    ):
        raise ValueError("The endpoint verifier differs from calibration")
    for group in POLICY:
        rule = card["policy"][group]
        if not (
            0 <= rule["confirm"] <= 1.01
            and 0 <= rule["add"] <= 1.01
            and 0 <= rule["margin"] <= 1
            and 0 <= rule["tipVeto"] <= 1.01
            and isinstance(rule["corroborate"], bool)
            and isinstance(rule["spanProof"], bool)
        ):
            raise ValueError("Invalid endpoint policy")
    raw_weights = REGISTRATION.with_name(card["weightsFile"]).read_bytes()
    if previous.sha(raw_weights) != card["weights"]:
        raise ValueError("Fold endpoint weights changed")
    with np.load(io.BytesIO(raw_weights), allow_pickle=False) as w:
        return card, dict(w)


def predict(photo, roof, g):
    card, weights = registered(REGISTRATION.read_bytes(), previous.REGISTRATION.read_bytes())
    return refine(photo, roof, g, previous.parent.predict(photo, roof, g), card["policy"], weights)
