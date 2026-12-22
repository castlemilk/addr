"""Image-only valley proposals and learned landing evidence in registered source pixels."""

import hashlib
import json
from functools import lru_cache
from io import BytesIO
from zipfile import BadZipFile

import numpy as np
import shapely
from shapely.geometry import LineString

from . import fold_retrace as base
from . import valley_branches as branch
from . import valley_endpoints as ends
from . import valley_junctions as junction
from . import valley_review_model as review

VERSION = "roof-valley-traces-v7"
WEIGHTS = base.WEIGHTS.with_name("valley-traces-v7.npz")
SOURCES = (
    "existing",
    "native strip",
    "fine strip",
    "junction strip",
    "joined strips",
    "trimmed strip",
    "corner return",
)


def fragments(raw, junctions, g):
    """Span distinct collinear fragments; trim a crossing strip at a measured internal junction."""
    if not len(raw):
        return branch.EMPTY, branch.EMPTY
    size, axes, normals = base._directions(raw)
    a, b = np.triu_indices(len(raw), 1)
    delta = raw[b].mean(axis=1) - raw[a].mean(axis=1)
    side = abs((delta * normals[a]).sum(axis=1)) * g
    cosine = abs((axes[a] * axes[b]).sum(axis=1))
    hits = np.flatnonzero((cosine > 0.98) & (side < 0.30))
    joined = branch.EMPTY
    if len(hits):
        i, j = a[hits], b[hits]
        proj = ((raw[j] - raw[i, :1]) * axes[i, None]).sum(axis=2)
        gap = np.maximum(proj.min(axis=1) - size[i], -proj.max(axis=1)) * g
        ok = np.flatnonzero((gap >= 0.06) & (gap <= 1.65))
        if len(ok):
            quality = side[hits[ok]] + gap[ok] * 0.20 + (1 - cosine[hits[ok]]) * 10
            use = ok[np.argsort(quality, kind="stable")[:64]]
            far = (
                np.linalg.norm(raw[i[use], :, None] - raw[j[use], None, :], axis=3)
                .reshape(-1, 4)
                .argmax(axis=1)
            )
            joined = np.stack((raw[i[use], far // 2], raw[j[use], far % 2]), axis=1)
    trimmed = []
    if len(junctions):
        delta = (junctions[None] - raw[:, :1]) * g
        along = (delta * axes[:, None]).sum(axis=2)
        side = abs((delta * normals[:, None]).sum(axis=2))
        for i in np.flatnonzero(size * g > 2.7):
            valid = np.flatnonzero(
                (side[i] < 0.27) & (along[i] > 1.0) & (along[i] < size[i] * g - 1.0)
            )
            for k in valid[np.argsort(side[i, valid], kind="stable")[:2]]:
                p = raw[i, 0] + axes[i] * along[i, k] / g
                trimmed.extend(([raw[i, 0], p], [p, raw[i, 1]]))
    return joined, np.asarray(trimmed).reshape(-1, 2, 2)


def proposals(photo, roof, g, checks, drawing):
    detected, votes, gray, origin, ctx = review.measurements(photo, roof, g)
    pts, _, native = detected
    raw, skeleton, nodes, corners, _, _ = ctx
    joined, trimmed = fragments(raw, nodes, g)
    arms = review.reflex_arms(skeleton, corners, g)
    blocks = [pts[:native], pts[native:], raw, joined, trimmed, arms]
    pp, src = branch._unique(
        np.concatenate(blocks),
        np.repeat(np.arange(1, len(blocks) + 1), [len(b) for b in blocks]),
        g,
    )
    if len(pp):
        within = shapely.covers(roof.buffer(0.002), shapely.linestrings(pp))
        pp, src = pp[within], src[within]
    points = np.concatenate([np.array([r["points"] for r in checks]).reshape(-1, 2, 2), pp])
    sources = np.r_[np.zeros(len(checks), int), src]
    if not len(points):
        return points, sources, np.empty((0, 0), np.float32)
    direct = branch._features(gray, origin, roof, points, np.full(len(points), 5), ctx, g)
    optical = review.alignment(points, pts, g)
    aligned = np.zeros((len(points), 16))
    for band, (lo, hi) in enumerate(((0, native), (native, len(pts)))):
        if hi > lo:
            agree = optical[:, lo:hi]
            aligned[:, band * 8 : band * 8 + 8] = np.column_stack(
                (agree.max(axis=1), (agree[:, :, None] * votes[None, lo:hi]).max(axis=1))
            )
    shape = []
    for name in ("ridge", "hip", "valley"):
        graph = np.asarray([r["points"] for r in drawing if r.get("kind") == name]).reshape(
            -1, 2, 2
        )
        if len(graph):
            support = review.alignment(points, graph, g).max(axis=1)
            gap = np.linalg.norm(points[:, :, None] - graph.reshape(-1, 2), axis=3).min(axis=2) * g
            shape.extend(
                (support, np.minimum(12, gap.min(axis=1)), np.minimum(12, gap.max(axis=1)))
            )
        else:
            shape.extend(
                (np.zeros(len(points)), np.full(len(points), 12), np.full(len(points), 12))
            )
    x = np.column_stack(
        (
            direct,
            junction.strip_signals(photo, roof, g, points),
            aligned,
            *shape,
            *(sources == i for i in range(len(SOURCES))),
        )
    )
    return points, sources, x.astype(np.float32)


def alternatives(edges, points, end, graph):
    options = ends.landings(edges, points, end, graph)
    if not options:
        return [], np.empty((0, 0), np.float32)
    measured = ends.choose(options, True)
    # A solid transverse step or connected fold takes precedence over a more distant perimeter.
    stop = measured["distance"] + 0.14 if measured and measured["kind"] != "eave" else np.inf
    options = sorted((r for r in options if r["distance"] <= stop), key=lambda r: r["distance"])
    rows = []
    for r in options:
        value = r["distance"]
        rows.append(
            [
                value,
                np.linalg.norm(points[1] - points[0]) * edges.gsd,
                r["support"],
                r["beyond"],
                r["support"] - r["beyond"],
                r["junction"],
                r["native"],
                r["span"],
                min(15, r["drop"]),
                r["kind"] == "eave",
                r["kind"] == "fold junction",
                measured is r,
                min(
                    (
                        abs(value - q["distance"])
                        for q in options
                        if q is not r and q["kind"] != r["kind"]
                    ),
                    default=5.0,
                ),
                value - options[0]["distance"],
            ]
        )
    return options, np.nan_to_num(np.asarray(rows, dtype=np.float32))


@lru_cache(maxsize=1)
def checkpoint():
    try:
        data = WEIGHTS.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if json.loads(WEIGHTS.with_suffix(".json").read_bytes())["checkpointSha256"] != digest:
            raise ValueError("Trace weights differ from their registration")
        with np.load(BytesIO(data), allow_pickle=False) as f:
            return dict(f), digest
    except (ValueError, KeyError, OSError, BadZipFile) as exc:
        raise base.FoldModelUnavailable("Valley trace weights unavailable") from exc


def probability(x, params):
    """Traverse every tree for this roof together, including small sets of landing options."""
    nodes = np.broadcast_to(params["start"], (len(x), len(params["start"])))
    samples = np.arange(len(x))[:, None]
    for _ in range(int(params["depth"])):
        left = x[samples, params["feature"][nodes]] <= params["cut"][nodes]
        nodes = np.where(
            params["leaf"][nodes],
            nodes,
            np.where(left, params["left"][nodes], params["right"][nodes]),
        )
    score = params["bias"] + params["value"][nodes].sum(axis=1)
    return 1 / (1 + np.exp(-np.clip(score, -40, 40)))


def estimates(x, params):
    return np.column_stack([probability(x, review.head(params, h)) for h in ("hit_", "known_")])


def swaps(points, x, values, checks, drawing, g):
    """Compare an additional trace with the actual check it could replace on this roof."""
    n = len(checks)
    slots = [
        i for i, r in enumerate(checks) if r.get("source") in ("surveyRanking", "junctionRanking")
    ]
    new = np.arange(n, len(points))
    if not slots or not len(new):
        return [], np.empty((0, 0), np.float32)
    hit, known = values[new].T
    # Carry both well-observed candidates and ambiguous high-probability creases to the comparator.
    shortlist = np.unique(
        np.concatenate(
            [
                new[np.argsort(-v, kind="stable")[:14]]
                for v in (hit * known, hit, hit * known - 0.45 * (1 - known))
            ]
        )
    )
    graph = [np.asarray(r["points"]) for r in drawing if r.get("kind") == "valley"]
    pairs = []
    for j in shortlist:
        if base._redundant(points[j], graph, g):
            continue
        for i in slots:
            if any(
                k != i
                and (
                    base._redundant(points[j], [points[k]], g)
                    or base._redundant(points[k], [points[j]], g)
                )
                for k in range(n)
            ):
                continue
            pairs.append((i, int(j)))
    if not pairs:
        return [], np.empty((0, 0), np.float32)
    old, extra = np.array(pairs).T
    delta = points[extra].mean(axis=1) - points[old].mean(axis=1)
    width, axis, normal = base._directions(points)
    geometry = np.column_stack(
        (
            abs((delta * normal[old]).sum(axis=1)) * g,
            abs((delta * axis[old]).sum(axis=1)) * g,
            abs((axis[old] * axis[extra]).sum(axis=1)),
            np.log(width[extra] / width[old]),
        )
    )
    return pairs, np.column_stack(
        (x[extra] - x[old], x[extra], x[old], values[extra], values[old], geometry)
    ).astype(np.float32)


def pair_estimates(features, params):
    return np.column_stack(
        [probability(features, review.head(params, h)) for h in ("gain_", "loss_")]
    )


def select(pairs, predictions, values, count, policy):
    selected = list(range(count))
    if not pairs:
        return selected
    old, new = np.asarray(pairs).T
    gain, loss = predictions.T
    loss_weight, margin, _, max_observable_shift, min_observable_change, max_old_hit = policy
    shift = abs(values[new, 1] - values[old, 1])
    admissible = (
        (shift <= max_observable_shift)
        & (values[new, 1] - values[old, 1] >= min_observable_change)
        & (values[old, 0] <= max_old_hit)
    )
    score = np.where(admissible, gain - loss_weight * loss - 0.20 * shift, -np.inf)
    k = int(np.argmax(score))
    if score[k] > margin:
        selected[old[k]] = int(new[k])
    return selected


def land(rows, edges, roof, drawing, g, params, threshold):
    if edges is None or not rows:
        return list(rows)
    inside = roof.buffer(0.002)
    result = []
    for row in rows:
        # Preserve a fitted receiving edge and shared graph junctions.
        measured = np.asarray(row["points"], float)
        graph = [r["points"] for r in drawing if r.get("id") != row.get("id")]
        paths = shapely.linestrings(np.asarray(graph).reshape(-1, 2, 2))
        fitted = measured.copy()
        existing = row.get("endpointFit") or {}
        updates = list(existing.get("ends", []))
        for end in (0, 1):
            tip = shapely.Point(measured[end])
            if (
                any(r["end"] == end for r in updates)
                or tip.distance(roof.boundary) * g <= 0.15
                or (len(paths) and np.min(shapely.distance(tip, paths)) * g < 0.18)
            ):
                continue
            options, x = alternatives(edges, measured, end, graph)
            if not options:
                continue
            probabilities = probability(x, review.head(params, "land_"))
            for k, r in enumerate(options):
                if (
                    probabilities[k] < threshold
                    or r["distance"] > 0.32 * np.linalg.norm(measured[1] - measured[0]) * g
                    or r["support"] < 0.52
                    or r["native"] < 8.0
                    or (r["kind"] != "eave" and (r["drop"] < 1.35 or r["junction"] < 0.52))
                ):
                    continue
                proposal = fitted.copy()
                proposal[end] = r["points"]
                if not inside.covers(LineString(proposal)):
                    continue
                extension = LineString([measured[end], proposal[end]])
                if len(paths):
                    cuts = shapely.intersection(extension, paths)
                    cuts = cuts[~shapely.is_empty(cuts)]
                    if len(cuts) and np.any(
                        shapely.distance(cuts, shapely.Point(proposal[end])) * g > 0.16
                    ):
                        continue
                fitted = proposal
                updates.append(
                    dict(end=end, receivingLine=r["kind"], extensionM=round(r["distance"], 3))
                )
                break
        if len(updates) > len(existing.get("ends", [])):
            row = {
                **row,
                "points": fitted.round(4).tolist(),
                "endpointFit": {
                    "measuredPoints": existing.get("measuredPoints", row["points"]),
                    "ends": updates,
                },
            }
        result.append(row)
    return result


def selected_rows(indices, points, sources, checks, values):
    return [
        checks[i]
        if i < len(checks)
        else dict(
            id=f"trace-valley-{i}",
            source=SOURCES[sources[i]],
            possibleKind="valley",
            points=points[i].round(5).tolist(),
            score=round(float(values[i, 0] * values[i, 1]), 5),
        )
        for i in indices
    ]


def fit_drawing(drawing, edges, roof, g, params, threshold):
    valleys = land(
        [r for r in drawing if r.get("kind") == "valley"],
        edges,
        roof,
        drawing,
        g,
        params,
        threshold,
    )
    updated = {r["id"]: r for r in valleys}
    return [updated.get(r["id"], r) for r in drawing]


def propose(photo, roof, g, checks, drawing, *, detail=None):
    params, _ = checkpoint()
    edges = ends.context(photo, roof, g, detail)
    rows = []
    if checks:
        points, sources, x = proposals(photo, roof, g, checks, drawing)
        values = estimates(x, params)
        pairs, contrast = swaps(points, x, values, checks, drawing, g)
        scores = pair_estimates(contrast, params) if pairs else None
        ids = select(pairs, scores, values, len(checks), params["policy"])
        rows = selected_rows(ids, points, sources, checks, values)
    threshold = params["policy"][2]
    return fit_drawing(drawing, edges, roof, g, params, threshold), land(
        rows, edges, roof, drawing, g, params, threshold
    )
