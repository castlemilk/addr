"""Consolidate competing ridge/valley traces into one physically supported, drawable line."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import roof_pair_axes as model

parent = model.parent


@dataclass
class Candidate:
    method: str
    points: list
    features: dict
    safe: float
    quality: float


@dataclass
class Competition:
    ids: tuple
    anchored: bool
    point: list
    axes: list
    prior_winner: str | None = None


def prepare(frame, original, visible, forests, pairs=None, original_decisions=()):
    voted = {frozenset((d["kept"], d["withdrawn"])): d["kept"] for d in original_decisions}
    live = {r["id"] for r in visible["lines"]}
    previous = {
        frozenset((d["kept"], d["withdrawn"])) for d in visible.get("parallelResolutions", [])
    }
    protected = {i for pair in previous for i in pair}
    choices, observations = [], []
    for pair in pairs if pairs is not None else model.pair_model.inspect(original, frame):
        ids = frozenset(original["lines"][i]["id"] for i in pair.indices)
        if ids & protected and (ids not in previous or any(p != ids and p & ids for p in previous)):
            continue
        if not ids <= live and (ids not in previous or len(ids & live) != 1):
            continue
        choice = model.proposals(frame, original, pair)
        if choice and choice.axes:
            choices.append((choice, pair.point))
            observations.extend(a.features for a in choice.axes)
    if not observations:
        return []
    x = np.stack(observations)
    safe = iter(model.forest_score(x, forests["safe"], True))
    quality = iter(model.forest_score(x, forests["quality"], False))
    return [
        Competition(
            choice.ids,
            choice.anchored,
            point,
            [
                Candidate(
                    axis.kind,
                    axis.points.tolist(),
                    dict(zip(model.AXIS_FEATURES, axis.features, strict=True)),
                    float(next(safe)),
                    float(next(quality)),
                )
                for axis in choice.axes
            ],
            voted.get(frozenset(choice.ids)),
        )
        for choice, point in choices
    ]


def best_axis(pair, policy, both):
    long = pair.axes[0]
    short = next((a for a in pair.axes if a.method == "short"), None)
    if short is None:
        return None
    x, y = long.features, short.features
    if x["two_native_peaks"] >= 0.4:
        return None
    if (
        x["is_ridge"]
        and pair.anchored
        and long.safe >= 0.65
        and long.quality >= short.quality + 0.25
    ):
        return long, "ridge joins both end hips", 4
    if both and pair.prior_winner is None:
        return None
    centre = next((a for a in pair.axes if a.method == "centre"), None)
    if (
        centre
        and x["is_ridge"]
        and x["base_span_ratio"] >= 0.94
        and x["gap_growth_m"] < 0.25
        and max(x["far_eave"], y["far_eave"]) < np.log1p(0.35)
        and min(x["wing_stations"], y["wing_stations"]) >= 0.8
        and max(x["wing_offset"], y["wing_offset"]) < 0.09
        and 0.5 <= x["gap_m"] <= 1.35
        and x["long_outside"] < 0.065
        and x["short_outside"] < 0.065
        and abs(x["wing_offset"] + y["wing_offset"] - x["gap_m"] / np.expm1(x["wing_width"]))
        < 0.027
        and max(x["native_overlap"], y["native_overlap"]) < 0.55
        and max(long.quality, short.quality) < 0.34
    ):
        return centre, "two gable ends and opposite eaves", 3
    if (
        x["is_valley"]
        and long.quality >= 0.24
        and x["first_corner"] >= 0.78
        and x["near_eave"] < np.log1p(0.25)
        and y["first_corner"] < 0.4
        and y["near_eave"] > np.log1p(0.5)
        and x["base_span_ratio"] < 0.82
        and x["short_outside"] < 0.10
        and x["unique_short_end"] < 0.5
    ):
        return long, "valley reaches the re-entrant eave", 3
    if not x["is_ridge"]:
        return None
    native = [
        a
        for a in pair.axes
        if a.method == "native"
        and a.safe >= policy["native"]
        and a.features["centred"] >= 0.80
        and a.features["polarity"] >= 0.72
        and a.features["native_full"] >= 0.85
        and 1.0 <= a.features["span_fraction"] <= 1.30
        and a.quality >= max(long.quality, short.quality) + 0.18
    ]
    if native:
        return max(native, key=lambda a: a.quality), "continuous ridge in the original aerial", 2
    if both and pair.prior_winner is not None:
        # The original verifier used roof-wing topology to select a duplicate. Recheck
        # its losing axis for a separate photographed endpoint before accepting that vote.
        previous, other = (long, short) if pair.prior_winner == pair.ids[0] else (short, long)
        independent_end = x["unique_short_end"] if previous is long else x["unique_long_end"]
        if (
            independent_end >= policy["independentEnd"]
            and other.safe >= 0.65
            and other.features["centred"] >= 0.60
        ):
            return None
        return previous, "wing geometry and original-aerial neighbour check", 1
    return None


def resolve(visible, competitions, policy):
    rows = {r["id"]: r for r in visible["lines"]}
    choices = []
    for pair in competitions:
        both = all(i in rows for i in pair.ids)
        result = best_axis(pair, policy, both)
        if result:
            axis, reason, priority = result
            choices.append((-priority, -axis.quality, pair.ids, pair, axis, reason))
    used, dropped, replacements, edits = set(), set(), {}, []
    resolutions = list(visible.get("parallelResolutions", []))
    for _, _, ids, pair, axis, reason in sorted(choices, key=lambda p: p[:3]):
        if used.intersection(ids):
            continue
        preferred = ids[int(axis.method == "short")]
        kept = preferred if preferred in rows else next(i for i in ids if i in rows)
        other = next(i for i in ids if i != kept)
        xy = np.asarray(axis.points, dtype=float)
        old = np.asarray(rows[kept]["points"], dtype=float)
        if (xy[1] - xy[0]) @ (old[1] - old[0]) < 0:
            xy = xy[::-1]
        points = (
            rows[kept]["points"]
            if np.allclose(xy, old, rtol=0, atol=1e-6)
            else xy.round(4).tolist()
        )
        if other not in rows and points == rows[kept]["points"]:
            continue
        used.update(ids)
        replacements[kept] = {**rows[kept], "points": points}
        if other in rows:
            dropped.add(other)
            resolutions.append(
                dict(
                    kept=kept,
                    withdrawn=other,
                    keptKind=rows[kept]["kind"],
                    withdrawnKind=rows[other]["kind"],
                    point=pair.point,
                    gapM=round(float(axis.features["gap_m"]), 3),
                    evidence=reason,
                )
            )
        edits.append(
            dict(
                lines=list(ids),
                kept=kept,
                method=axis.method,
                basis=reason,
                before=rows[kept]["points"],
                after=points,
                gapM=round(float(axis.features["gap_m"]), 3),
            )
        )
    resolved = {frozenset(d["lines"]) for d in edits}

    def pending(key):
        return [
            c
            for c in visible.get(key, [])
            if not dropped.intersection(c["lines"]) and frozenset(c["lines"]) not in resolved
        ]

    return {
        **visible,
        "lines": [replacements.get(i, r) for i, r in rows.items() if i not in dropped],
        "parallelResolutions": resolutions,
        "parallelChecks": pending("parallelChecks"),
        "disputedPairs": pending("disputedPairs"),
        "axisAdjustments": edits,
    }


@lru_cache(maxsize=2)
def release(raw, parent_raw):
    card, weights = model.registered(raw, parent_raw)
    if card["selection"] != model.pair_model.sha(Path(__file__).read_bytes()):
        raise ValueError("Fold-axis selection changed since validation")
    parent.registered(parent_raw, parent.consensus.REGISTRATION.read_bytes())
    return card, model.forests(weights)


def refine(photo, roof, g, versions, card, forests, checkpoint):
    frame = model.optical.Aerial(photo, roof, g)
    output = []
    for review in (False, True):
        a, b = versions["v14"], versions["v17.1"]
        if review:
            a, b = a["reviewCrests"], b["reviewCrests"]
        prior_layer = versions["v15"]["reviewCrests"] if review else versions["v15"]
        choices = prepare(
            frame, a, b, forests, original_decisions=prior_layer["parallelResolutions"]
        )
        output.append(resolve(b, choices, card["policy"]))
    return {
        **output[0],
        "reviewCrests": output[1],
        "version": model.VERSION,
        "checkpointSha256": checkpoint,
    }


def predict(photo, roof, g):
    raw = model.REGISTRATION.read_bytes()
    card, forests = release(raw, parent.REGISTRATION.read_bytes())
    base = parent.prior.parent.predict(photo, roof, g)
    previous = parent.consensus.releases()
    versions = parent.consensus.hypotheses(photo, roof, g, base, previous)
    versions["v17.1"] = parent.protect(photo, roof, g, versions, previous[1][1])
    return refine(photo, roof, g, versions, card, forests, model.pair_model.sha(raw))
