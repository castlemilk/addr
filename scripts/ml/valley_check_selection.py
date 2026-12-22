"""Compare competing review checks using survey and ridge-end evidence on the same physical arm."""

import hashlib
import json
from functools import lru_cache
from io import BytesIO
from zipfile import BadZipFile

import numpy as np

from . import fold_retrace as base
from . import fold_valleys, valley_branches, valley_junctions, valley_priority

WEIGHTS = base.WEIGHTS.with_name("valley-endpoint-checks-v5.npz")
VERSION = "roof-valley-endpoints-v5"


@lru_cache(maxsize=1)
def checkpoint():
    try:
        raw = WEIGHTS.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != json.loads(WEIGHTS.with_suffix(".json").read_bytes())["checkpointSha256"]:
            raise ValueError("Incorrect review selection weights")
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            return dict(data), digest
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        raise base.FoldModelUnavailable(
            "Valley endpoint selection weights are unavailable"
        ) from exc


def entries(current, survey, trace, drawing, gsd):
    # Keep the original measured geometry and ordering when selections tie.
    if not current:
        return []
    rows = {r["id"]: r for r in [*current, *survey]}
    typed = [np.asarray(r["points"]) for r in drawing if r.get("kind") == "valley"]
    for row in trace.get("junctionChecks", []):
        if (
            row["id"] not in rows
            and row["source"] == "junctionRanking"
            and not base._redundant(np.asarray(row["points"]), typed, gsd)
        ):
            rows[row["id"]] = row
    return list(rows.values())


def features(photo, roof, gsd, rows, survey, trace, *, detections=None):
    pts = np.asarray([r["points"] for r in rows])
    length, axes, _ = base._directions(pts)
    evidence = valley_junctions.strip_signals(photo, roof, gsd, pts)
    share, err, convex, _, concave, _ = base._corners(roof, pts, axes, gsd)
    in_ray, out_ray, _, _ = fold_valleys._corner_context(roof, pts, axes, gsd)

    def support(pool):
        if not pool:
            return np.zeros(len(rows))
        targets = np.array([r["points"] for r in pool])
        # Length in both directions distinguishes a complete return from one cap fragment.
        aligned = np.sqrt(
            valley_priority.optical_overlap(pts, targets, gsd)
            * valley_priority.optical_overlap(targets, pts, gsd).T
        )
        return (aligned * [r["score"] for r in pool]).max(axis=1)

    projected = support(survey)
    junction = support(trace.get("junctionChecks", []))
    detected, x, _ = (
        detections if detections is not None else fold_valleys.candidates(photo, roof, gsd)
    )
    rgb = np.zeros((len(rows), 4))
    if len(detected):
        alignment = valley_priority.optical_overlap(pts, detected, gsd)
        votes = base.probabilities(x, base._checkpoint()[0])
        # Include the native LiDAR-trained detector's valley, hip and ridge evidence.
        rgb = (alignment[:, :, None] * votes).max(axis=1)
    return np.column_stack(
        (
            projected,
            junction,
            rgb,
            err,
            np.full(len(rows), share),
            np.log1p(convex),
            np.log1p(concave),
            in_ray,
            out_ray,
            np.log1p(length * gsd),
            evidence,
            np.full(len(rows), np.log1p(roof.area * gsd**2)),
        )
    )


def options(rows, current, survey, trace, gsd):
    from itertools import combinations

    ids = {r["id"]: i for i, r in enumerate(rows)}
    original = tuple(ids[r["id"]] for r in current)
    old = {ids[r["id"]] for r in survey}
    fixed = {i for i in original if rows[i]["source"] not in ("surveyRanking", "junctionRanking")}
    fine = [r["points"] for r in trace["visibleSeams"] if r.get("source") == "finerAerial"]
    for i in original:
        # Released survey checks above the trained retention threshold have already
        # qualified for a slot. Additional candidates may compete for the other slot.
        if rows[i]["source"] == "surveyRanking" and rows[i]["score"] >= trace.get(
            "retainSurveyScore", np.inf
        ):
            fixed.add(i)
        if (
            fine
            and valley_branches._alignment(np.array([rows[i]["points"]]), np.asarray(fine), gsd)[0]
            >= 0.65
        ):
            fixed.add(i)
    choices = [original]
    for pair in combinations(range(len(rows)), len(original)):
        if set(pair) == set(original) or not fixed.issubset(pair):
            continue
        # Each detector has already checked the distinctness of its own pair.
        if len(pair) == 2 and not old.issuperset(pair):
            a, b = (np.asarray(rows[i]["points"]) for i in pair)
            if base._redundant(a, [b], gsd) or base._redundant(b, [a], gsd):
                continue
        choices.append(pair)
    return choices


def utility(x, params):
    def head(prefix):
        model = {k[len(prefix) :]: v for k, v in params.items() if k.startswith(prefix)}
        return valley_branches.probabilities(x, model)

    length = {k[7:]: v for k, v in params.items() if k.startswith("metres_")}
    return head("match_"), head("wrong_"), np.maximum(0, valley_branches.tree_scores(x, length))


def select(current, survey, trace, photo, roof, gsd, drawing):
    rows = entries(current, survey, trace, drawing, gsd)
    if len(rows) <= len(current):
        return current
    choices = options(rows, current, survey, trace, gsd)
    if len(choices) == 1:
        return current
    params, _ = checkpoint()
    hit, wrong, length = utility(features(photo, roof, gsd, rows, survey, trace), params)
    scores = hit + float(params["lengthWeight"]) * length - float(params["penalty"]) * wrong
    original = set(choices[0])
    winner = max(
        choices,
        key=lambda ix: scores[list(ix)].sum() - float(params["margin"]) * len(set(ix) - original),
    )
    return [rows[i] for i in winner]
