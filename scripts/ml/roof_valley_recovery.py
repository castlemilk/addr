"""Recheck predicted valleys and recover missed branches from photographed junctions."""

import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

from . import roof_valley_network as optical
from . import valley_endpoints, valley_junctions, valley_traces
from . import valley_recovery_evidence as evidence
from . import valley_span_agreement as prior

REGISTRATION = prior.REGISTRATION.with_name("valley-recovery-v14.json")
VERSION = "direct-roof-valleys-v14"
MIN_PROPOSAL = 0.12
PROPOSAL_SOURCES = {"directValleyNet", "opticalValleyNet"}


def choices(pool, weights):
    if pool is None:
        return {}, []
    scores = evidence.branch.probabilities(pool.features, weights)
    old = {key: float(scores[i]) for key, i in pool.existing.items()}
    count = len(old)
    order = count + np.argsort(-scores[count:], kind="stable")
    new = []
    for i in order[:128]:
        if scores[i] < MIN_PROPOSAL:
            break
        new.append(
            dict(
                id=f"recovered-valley-{i - count + 1}",
                kind="valley",
                source="roofValleyRecovery",
                points=pool.points[i].round(4).tolist(),
                score=round(float(scores[i]), 6),
            )
        )
    return old, new


def retained(lines, confidence, minimum):
    keep, rejected = [], []
    for r in lines:
        score = confidence.get(evidence.axis_key(r)) if r["kind"] == "valley" else None
        if score is not None and score < minimum and r.get("source") in PROPOSAL_SOURCES:
            rejected.append(r["id"])
        else:
            keep.append(r)
    return keep, rejected


def alternate_axes(layer, other):
    # V13 can display two different measured positions for the same valley in
    # automatic and review mode. A new fragment on the discarded axis is a duplicate.
    original = {r["id"]: r for r in other["lines"] if r.get("source") == "directValleyNet"}
    return [
        np.asarray(original[r["id"]]["points"])
        for r in layer["lines"]
        if r.get("source") == "opticalValleyAlignment" and r["id"] in original
    ]


def inside_outline(rows, roof):
    # Coordinates are stored to four decimal places. At a slanted eave that can
    # put a valid endpoint up to half a rounding unit outside along each axis.
    tolerance = roof.buffer(np.sqrt(2) * 0.00005)
    kept = []
    for row in rows:
        axis = LineString(row["points"])
        if roof.covers(axis):
            kept.append(row)
        elif tolerance.covers(axis):
            clipped = axis.intersection(roof)
            if clipped.geom_type == "LineString" and len(clipped.coords) == 2:
                kept.append({**row, "points": [list(p) for p in clipped.coords]})
    return kept


def paired_returns(photo, roof, g, baseline):
    seeds = [r["points"] for r in baseline["lines"] if r["kind"] == "valley"]
    if not seeds:
        return []
    points, features, mates = valley_junctions.measurements(photo, roof, g)
    if not len(points):
        return []
    indices = valley_junctions.recurring_arms(points, features, mates, seeds, g)
    candidates = [
        dict(
            id=f"paired-valley-{i}",
            kind="valley",
            source="pairedRidgeReturns",
            points=points[i].round(4).tolist(),
            score=round(float(features[i, 0]), 6),
        )
        for i in indices
    ]
    if not candidates:
        return []
    params, _ = valley_traces.checkpoint()
    landed = valley_traces.land(
        candidates,
        valley_endpoints.context(photo, roof, g),
        roof,
        baseline["lines"],
        g,
        params,
        params["policy"][2],
    )
    return sorted(inside_outline(landed, roof), key=lambda r: -r["score"])


def additions(keep, ranked, g, threshold, limit, reserved=()):
    occupied = [np.asarray(r["points"]) for r in keep]
    selected = []
    for candidate in ranked:
        if candidate["score"] < threshold or len(selected) >= limit:
            break
        p = np.array(candidate["points"])
        if not optical.conflict(p, occupied, g) and not any(
            optical.direct.duplicate(p, q, g) for q in reserved
        ):
            occupied.append(p)
            selected.append(candidate)
    return selected


def layer(previous, confidence, ranked, g, policy, *, reserved=(), pairs=()):
    keep, rejected = retained(previous["lines"], confidence, policy["retain"])
    extra = additions(keep, ranked, g, policy["add"], policy["limit"], reserved)
    drawing = keep + extra
    paired = additions(drawing, pairs, g, policy.get("paired", 1.01), 3, reserved)
    return {**previous, "lines": drawing + paired, "withdrawnValleys": rejected}


@lru_cache(maxsize=2)
def registered(raw, parent_raw):
    card = json.loads(raw)
    if card["version"] != VERSION or card["parent"] != hashlib.sha256(parent_raw).hexdigest():
        raise ValueError("Recovery model does not match the earlier registered drawing")
    if (
        card["evidence"] != hashlib.sha256(Path(evidence.__file__).read_bytes()).hexdigest()
        or card["selector"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        or card["branchWeights"] != evidence.branch.checkpoint()[1]
        or card["endpointWeights"] != valley_traces.checkpoint()[1]
    ):
        raise ValueError("Recovery evidence differs from the calibrated model")
    if not (
        0 <= card["review"]["retain"] <= card["automatic"]["retain"] <= 1
        and MIN_PROPOSAL <= card["review"]["add"] <= card["automatic"]["add"] <= 1.01
        and MIN_PROPOSAL <= card["review"]["paired"] <= card["automatic"]["paired"] <= 1.01
    ):
        raise ValueError("Invalid valley recovery thresholds")
    weights = REGISTRATION.with_name(card["weightsFile"]).read_bytes()
    if hashlib.sha256(weights).hexdigest() != card["weights"]:
        raise ValueError("Valley recovery weights differ from the release")
    with np.load(io.BytesIO(weights), allow_pickle=False) as blob:
        return card, dict(blob)


def refine(photo, roof, g, previous, card, weights):
    pool = evidence.measure(photo, roof, g, previous)
    confidence, ranked = choices(pool, weights)
    other = previous["reviewCrests"]
    pairs = (
        paired_returns(photo, roof, g, previous)
        if pool is not None and card["review"]["paired"] <= 1
        else []
    )
    automatic = layer(
        previous,
        confidence,
        ranked,
        g,
        card["automatic"],
        reserved=alternate_axes(previous, other),
        pairs=pairs,
    )
    review = layer(
        other,
        confidence,
        ranked,
        g,
        card["review"],
        reserved=alternate_axes(other, previous),
        pairs=pairs,
    )
    status = previous["status"]
    if automatic["lines"] or automatic["apexes"]:
        status = "predicted"
    elif previous["lines"]:
        status = "no_supported_lines"
    return {
        **automatic,
        "status": status,
        "version": VERSION,
        "checkpointSha256": hashlib.sha256(REGISTRATION.read_bytes()).hexdigest(),
        "reviewCrests": review,
    }


def predict(photo, roof, g):
    card, weights = registered(REGISTRATION.read_bytes(), prior.REGISTRATION.read_bytes())
    return refine(photo, roof, g, prior.predict(photo, roof, g), card, weights)
