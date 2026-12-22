"""Select two distinct measured roof valleys using native strips, return corners and competing checks."""

import hashlib
import json
from functools import lru_cache
from io import BytesIO
from zipfile import BadZipFile

import numpy as np
import shapely

from . import fold_retrace as base
from . import (
    fold_valleys,
    valley_priority,
)
from . import (
    valley_branches as branch,
)
from . import (
    valley_check_selection as prior,
)

VERSION = "roof-valley-review-v6"
WEIGHTS = base.WEIGHTS.with_name("valley-review-v6.npz")


@lru_cache(maxsize=1)
def checkpoint():
    try:
        raw = WEIGHTS.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != json.loads(WEIGHTS.with_suffix(".json").read_bytes())["checkpointSha256"]:
            raise ValueError("Review model does not match its registration")
        with np.load(BytesIO(raw), allow_pickle=False) as src:
            return dict(src), digest
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        raise base.FoldModelUnavailable("Valley review model unavailable") from exc


def alignment(query, pool, gsd):
    """Require support along both segments, so a short cap fragment cannot explain an entire valley."""
    if not len(pool):
        return np.zeros((len(query), 0))
    return np.sqrt(
        valley_priority.optical_overlap(query, pool, gsd)
        * valley_priority.optical_overlap(pool, query, gsd).T
    )


def measurements(photo, roof, g):
    detection = fold_valleys.candidates(photo, roof, g)
    lines, features, _ = detection
    votes = np.empty((0, 7))
    if len(lines):
        specialist = fold_valleys.features(photo, roof, g, lines, features)
        votes = np.column_stack(
            (
                base.probabilities(features, base._checkpoint()[0]),
                base.probabilities(specialist, fold_valleys.checkpoint()[0]),
            )
        )
    origin = np.maximum(0, np.floor(roof.bounds[:2]).astype(int) - 3)
    high = np.minimum(photo.size, np.ceil(roof.bounds[2:]).astype(int) + 4)
    gray = np.asarray(photo.crop((*origin, *high)).convert("L"))
    simple, corners, rays, convex = branch._outline(roof, g)
    raw = branch._optical(gray, origin, roof, g)
    skeleton = branch._skeleton(simple, origin, g)
    nodes = branch._junctions(raw, g)
    return detection, votes, gray, origin, (raw, skeleton, nodes, corners, rays, convex)


def reflex_arms(skeleton, corners, g):
    if not len(corners) or not len(skeleton):
        return branch.EMPTY
    gap = np.linalg.norm(skeleton[:, :, None] - corners, axis=3).min(axis=(1, 2)) * g
    return skeleton[gap < 0.25]


def additional(rows, drawing, measure, photo, roof, g):
    (lines, _, native), votes, _, _, ctx = measure
    fixed = [r["points"] for r in drawing if r.get("kind") == "valley"]

    # A close parallel, independently measured crease can be a better representative of
    # the same branch. It may compete with the incumbent but cannot take both slots.
    def add(points, scores, source, minimum):
        if not len(points):
            return
        eligible = shapely.covers(roof.buffer(0.002), shapely.linestrings(points))
        selected = branch.select(
            points, np.where(eligible, scores, -1.0), g, existing=fixed, minimum=minimum, limit=4
        )
        for i in selected:
            p = points[i]
            if any(
                np.max(np.linalg.norm(p - q, axis=1)) * g < 0.11
                for r in rows
                for q in (np.asarray(r["points"]), np.asarray(r["points"])[::-1])
            ):
                continue
            rows.append(
                dict(
                    id=f"valley-{source}-{i}",
                    possibleKind="valley",
                    source=source,
                    points=p.tolist(),
                    score=round(float(scores[i]), 5),
                )
            )

    if native:
        add(lines[:native], 0.5 * (votes[:native, 3] + votes[:native, 5]), "nativeCrease", 0.015)
    raw, skeleton, _, corners, _, _ = ctx
    arms = reflex_arms(skeleton, corners, g)
    if not len(arms) or not len(raw):
        return
    from .valley_junctions import strip_signals

    length = np.linalg.norm(arms[:, 1] - arms[:, 0], axis=1) * g
    optical = branch._alignment(arms, raw, g)
    strength = strip_signals(photo, roof, g, arms)[:, 0]
    supported = (length >= 1.25) & (optical >= 0.17) & (strength >= 5)
    add(arms, np.where(supported, optical * np.minimum(1, strength / 20), 0), "eaveCrease", 0.10)


def compile_roof(current, survey, trace, photo, roof, g, drawing):
    rows = prior.entries(current, survey, trace, drawing, g)
    if not current or all(r["source"] not in ("surveyRanking", "junctionRanking") for r in current):
        return None
    measure = measurements(photo, roof, g)
    det, votes, gray, origin, ctx = measure
    old_size = len(rows)
    additional(rows, drawing, measure, photo, roof, g)
    opts = prior.options(rows, current, survey, trace, g)
    if len(opts) == 1:
        return None
    x0 = prior.features(photo, roof, g, rows, survey, trace, detections=det)
    # Determine the exact released v5 pair on its original pool, including tied solutions.
    par, _ = prior.checkpoint()
    hit, wrong, length = prior.utility(x0, par)
    old_scores = hit + float(par["lengthWeight"]) * length - float(par["penalty"]) * wrong
    orig = set(opts[0])
    eligible = [p for p in opts if all(i < old_size for i in p)]
    incumbent = max(
        eligible, key=lambda p: sum(old_scores[list(p)]) - float(par["margin"]) * len(set(p) - orig)
    )
    pts = np.array([r["points"] for r in rows])
    direct = branch._features(gray, origin, roof, pts, np.full(len(rows), 5), ctx, g)
    direct_vote = branch.probabilities(direct, branch.checkpoint()[0])
    raw, skeleton, _, corners, _, _ = ctx
    detected, _, native = det
    joint = alignment(pts, detected, g)

    def support(lo, hi):
        if lo == hi:
            return np.zeros((len(rows), 8))
        a = joint[:, lo:hi]
        return np.column_stack((a.max(axis=1), (a[:, :, None] * votes[None, lo:hi]).max(axis=1)))

    f = np.column_stack(
        (
            x0,
            direct,
            direct_vote,
            support(0, native),
            support(native, len(detected)),
            branch._alignment(pts, reflex_arms(skeleton, corners, g), g),
            [r["score"] for r in rows],
            *[
                [r["source"] == s for r in rows]
                for s in ("junctionRanking", "surveyRanking", "nativeCrease", "eaveCrease")
            ],
            np.full(len(rows), len(corners)),
            np.full(len(rows), len(raw) * 100 / max(1, roof.area * g * g)),
            hit,
            wrong,
            length,
        )
    ).astype(np.float32)
    return rows, opts, incumbent, f


def head(par, prefix):
    return {k[len(prefix) :]: v for k, v in par.items() if k.startswith(prefix)}


def row_estimates(x, par):
    return np.column_stack(
        (
            branch.probabilities(x, head(par, "hit_")),
            branch.probabilities(x, head(par, "wrong_")),
            np.maximum(0, branch.tree_scores(x, head(par, "length_"))),
        )
    )


def contrasts(x, i, j):
    # Relative and absolute support from the receiver and competing crease on the same roof.
    return np.column_stack((x[i] - x[j], x[i], x[j]))


def indices(n):
    a, b = np.triu_indices(n, 1)
    return np.r_[a, b], np.r_[b, a]


def batch_votes(features, par):
    """Score in batches while comparing each crease only to creases on its own roof."""
    rows = [x for x in features if x is not None]
    if not rows:
        return [None] * len(features)
    estimates = row_estimates(np.vstack(rows), par)
    pairs = []
    first = []
    n = 0
    for x in rows:
        a, b = indices(len(x))
        pairs.append(contrasts(x, a, b))
        first.append(a + n)
        n += len(x)
    group = np.concatenate(first)
    pref = branch.probabilities(np.vstack(pairs), head(par, "pair_"))
    avg = np.bincount(group, weights=pref, minlength=n) / np.maximum(
        1, np.bincount(group, minlength=n)
    )
    sig = np.column_stack((estimates, avg))
    pos = 0
    out = []
    for x in features:
        if x is None:
            out.append(None)
        else:
            out.append(sig[pos : pos + len(x)])
            pos += len(x)
    return out


def votes(x, par):
    return batch_votes([x], par)[0]


def evidence_scores(signals):
    hit, wrong, _, _ = signals.T
    # Where height supervision rarely resolves either class, a low wrong-fold vote
    # is weak evidence for a valley. Estimate the true share among resolved examples.
    comparable = np.minimum(1, hit + wrong)
    return np.column_stack((signals, hit / (0.10 + comparable), comparable))


def row_values(signals, weights):
    if len(weights) == 4:
        penalty, metres, relative, _ = weights
        return signals @ np.array([1, -penalty, metres, relative])
    penalty, metres, relative, conditional, comparable, _ = weights
    return evidence_scores(signals) @ np.array(
        [1, -penalty, metres, relative, conditional, comparable]
    )


def choice(opts, inc, signals, weights):
    score = row_values(signals, weights)
    margin = weights[-1]
    current = set(inc)
    # A tie keeps the released, already measured pair.
    order = [inc] + [p for p in opts if set(p) != current]
    return max(order, key=lambda p: score[list(p)].sum() - margin * len(set(p) - current))


def select(current, survey, trace, photo, roof, g, drawing):
    record = compile_roof(current, survey, trace, photo, roof, g, drawing)
    if record is None:
        return current
    rows, opts, inc, x = record
    par, _ = checkpoint()
    selected = choice(opts, inc, votes(x, par), par["policy"])
    return [rows[i] for i in selected]
