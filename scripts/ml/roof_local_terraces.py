"""Detect a change of roof level from the local surfaces, even on a mixed building."""

import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
from shapely.geometry import LineString
from shapely.geometry.polygon import orient

from . import roof_terrace_steps as terraces
from .roof_end_surfaces import projections

VERSION = "local-terrace-steps-v2"
CARD = Path(__file__).parent / "data/fold-model" / (VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")


@cache
def registered():
    card = json.loads(CARD.read_bytes())
    if (
        card["version"] != VERSION
        or card["weightsSha256"] != hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    ):
        raise ValueError("Local terrace weights do not match their release")
    with np.load(WEIGHTS, allow_pickle=False) as pack:
        return card, dict(pack)


def proposal_set(readers, roof, g):
    """Geometry candidates, physical bay mouths and finite optically visible spans."""
    proposals = {}
    bounds = roof.buffer(0.0002 / g)

    def add(path, source):
        # Register all views in original pixels. Prefer a structural endpoint over an image segment.
        key = tuple(sorted(tuple(p) for p in np.rint(path * g / 0.18).astype(int)))
        if key in proposals:
            proposals[key][1] = max(source, proposals[key][1])
        elif bounds.covers(LineString(path)):
            proposals[key] = [path, source]

    for shape in projections(roof, g):
        add(shape[[0, 3]], 2)
    for r in readers:
        for q in terraces.candidates(r):
            add(q / r.scale + r.origin, 1)
        lines = r.segments
        if not len(lines):
            continue
        length = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1) * r.g
        lateral = r.sample(r.distance, lines, [-0.42, 0.42], 9)
        eligible = (length >= 1.65) & ((lateral.min(axis=2) > 0.13).mean(axis=1) >= 0.68)
        # Short equipment edges and a large tiled roof can supply hundreds of segments.
        for i in np.flatnonzero(eligible)[np.argsort(-length[eligible], kind="stable")[:55]]:
            add(lines[i] / r.scale + r.origin, 0)
    return (
        np.array([v[0] for v in proposals.values()], dtype=float).reshape(-1, 2, 2),
        np.array([v[1] for v in proposals.values()], dtype=np.int8),
    )


def view_features(r, paths, source):
    """Symmetric cross-sections, endpoint shoulders, two surface textures and plan support."""
    p = (paths - r.origin) * r.scale
    delta = p[:, 1] - p[:, 0]
    length = np.linalg.norm(delta, axis=1)
    u = delta / np.maximum(length[:, None], 1e-6)
    ring = np.array(orient(r.roof.simplify(0.16 / r.g), sign=1).exterior.coords[:-1])
    before, after = ring - np.roll(ring, 1, axis=0), np.roll(ring, -1, axis=0) - ring
    reflex = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0] < -0.015 / r.g**2
    near = np.linalg.norm(p[:, :, None] - ring, axis=3) * r.g
    corner = near.min(axis=2)
    elbow = near[:, :, reflex].min(axis=2) if reflex.any() else np.full(corner.shape, 20)
    dist = r.sample(r.distance, p, [-0.7, 0, 0.7], 15)
    idx = near.argmin(axis=2)
    apart = abs(idx[:, 0] - idx[:, 1])
    values = [
        source,
        np.log1p(length * r.g),
        length / np.sqrt(r.roof.area),
        r.alignment(p),
        corner.min(axis=1),
        corner.max(axis=1),
        elbow.min(axis=1),
        elbow.max(axis=1),
        np.minimum(apart, len(ring) - apart),
        np.full(len(p), np.log1p(r.roof.area * r.g**2)),
        np.quantile(dist[:, :, 1], 0.15, axis=1),
        (dist.min(axis=2) > 0.14).mean(axis=1),
    ]
    offsets = [-1.55, -1.0, -0.65, -0.36, -0.18, 0, 0.18, 0.36, 0.65, 1.0, 1.55]
    rgb = r.sample(r.rgb, p, offsets, 15)
    gray = rgb.mean(axis=3)
    a, b = np.median(rgb[:, :, :3], axis=2), np.median(rgb[:, :, -3:], axis=2)
    diff = a - b
    values += [
        np.linalg.norm(np.median(diff, axis=1), axis=1),
        np.mean(np.linalg.norm(diff, axis=2), axis=1),
        np.max(abs((np.sign(diff) * (abs(diff) > 10)).mean(axis=1)), axis=1),
    ]
    for side_feature in (
        lambda s: np.std(s.mean(axis=3), axis=(1, 2)),
        lambda s: np.median(np.ptp(s.mean(axis=3), axis=2), axis=1),
        lambda s: np.mean(s, axis=(1, 2, 3)),
        lambda s: np.median(s[:, :, :, 1] - s[:, :, :, 0], axis=(1, 2)),
        lambda s: np.median(s[:, :, :, 2] - s[:, :, :, 0], axis=(1, 2)),
    ):
        v = np.stack([side_feature(rgb[:, :, :3]), side_feature(rgb[:, :, -3:])], axis=1)
        values += [v.min(axis=1), v.max(axis=1)]
    near_seam = gray[:, :, 3:8]
    flank = np.stack([gray[:, :, :3].mean(axis=2), gray[:, :, -3:].mean(axis=2)], axis=2)
    light = near_seam.max(axis=2) - flank.max(axis=2)
    dark = flank.min(axis=2) - near_seam.min(axis=2)
    for signal in (light, dark, np.ptp(near_seam, axis=2), abs(gray[:, :, 2] - gray[:, :, -3])):
        values.extend(
            [np.quantile(signal, 0.25, axis=1), signal.mean(axis=1), (signal > 18).mean(axis=1)]
        )
    # A wall/parapet continuing across a side projection stays visible at the shoulders.
    central = np.median(near_seam, axis=1)
    shoulders = []
    for end, direction in ((0, -1), (1, 1)):
        q = p[:, end, None] + np.array([0.12, 1.15])[None, :, None] * (direction * u[:, None] / r.g)
        shoulder = r.sample(r.gray, q, offsets, 7)
        if direction < 0:
            shoulder = shoulder[:, :, ::-1]
        profile = np.median(shoulder[:, :, 3:8], axis=1)
        peak = np.median(shoulder[:, :, 3:8].max(axis=2), axis=1)
        shoulders.append(
            np.stack(
                [
                    np.mean(abs(central - profile), axis=1),
                    peak,
                    abs(peak - np.median(near_seam.max(axis=2), axis=1)),
                    np.mean((shoulder[:, :, 3:8].max(axis=2) > 150), axis=1),
                ],
                axis=1,
            )
        )
    s, t = shoulders
    out = np.column_stack([*values, np.minimum(s, t), np.maximum(s, t)])
    return out.astype(np.float32)


def observations(readers, roof, g):
    p, source = proposal_set(readers, roof, g)
    if not len(p):
        return p, source, None
    views = np.stack([view_features(r, p, source) for r in readers])
    # Also train the same heads on single captures; sight in one season can differ markedly.
    x = np.column_stack(
        [
            views.mean(axis=0),
            abs(views.max(axis=0) - views.min(axis=0))[:, 12:],
            np.full(len(p), len(readers) > 1),
        ]
    )
    return p, source, x.astype(np.float32)


def predict_head(x, weights, name):
    """Evaluate the exported numeric gradient-boosted trees without the training runtime."""
    feature, threshold, left, right, value, roots, bias = (
        weights[name + "_" + k]
        for k in ("feature", "threshold", "left", "right", "value", "roots", "bias")
    )
    nodes = np.broadcast_to(roots, (len(x), len(roots))).copy()
    rows = np.arange(len(x))[:, None]
    while True:
        f = feature[nodes]
        active = f >= 0
        if not active.any():
            break
        nodes = np.where(
            active,
            np.where(x[rows, np.maximum(f, 0)] <= threshold[nodes], left[nodes], right[nodes]),
            nodes,
        )
    return 1 / (1 + np.exp(-(bias[0] + value[nodes].sum(axis=1))))


def scores(x, weights):
    flat = predict_head(x, weights, "flat")
    step = predict_head(x, weights, "step")
    return step * np.sqrt(flat), flat


def select(paths, sources, score, flat, cuts, g, existing=()):
    accepted = list(existing)
    keep = []
    sizes = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1) * g
    limit = np.asarray(cuts)[sources]
    for i in np.argsort(-(score + 0.025 * np.log1p(sizes)), kind="stable"):
        if score[i] < limit[i] or flat[i] < 0.5 or not terraces.distinct(paths[i], accepted, g):
            continue
        accepted.append(paths[i])
        keep.append(i)
    return keep


def revise(graph, family, readers, roof, g, *, surface=None):
    from . import roof_terrace_relief as relief

    if graph.get("heightSource"):
        return graph
    card, weights = registered()
    with_heights = relief.usable(surface, roof, g)
    rgb = observations(readers, roof, g)
    p, s, x = relief.observations(readers, roof, g, surface, rgb) if with_heights else rgb
    old = graph.get("terraceSteps", [])
    folds = [np.asarray([q["points"][0], q["points"][-1]]) for q in graph["lines"]]
    chosen = []
    if x is not None:
        scores_, flat = relief.scores(x, weights) if with_heights else scores(x, weights)
        thresholds = np.asarray(card["laserCuts"] if with_heights else card["cuts"])[s]
        automatic = (scores_ >= thresholds) & (flat >= 0.5)
        if with_heights:
            from .roof_terrace_platforms import verified_scores

            # Retain an accepted photographic boundary when its local height change agrees.
            if rgb[2] is not None:
                count = len(rgb[0])
                photo_score, photo_flat = scores(rgb[2], weights)
                corroborated = (
                    (photo_score >= np.asarray(card["cuts"])[rgb[1]])
                    & (photo_flat >= 0.5)
                    & (x[:count, 0] >= 0.8)
                    & (x[:count, 1] >= 0.42)
                    & (x[:count, 3] >= 0.75)
                )
                automatic[:count] |= corroborated
                scores_[:count] = np.maximum(
                    scores_[:count], np.where(corroborated, photo_score, 0.0)
                )
            platform = verified_scores(readers, roof, g, p, s, surface, card, weights)
            automatic |= platform > 0
            scores_ = np.maximum(scores_, platform)
        if with_heights:
            from .roof_terrace_extents import corroboration, spans
            from .roof_terrace_extents import features as extent_features

            if min(card.get("extentCut", 1.01), card.get("spanAgreementCut", 1.01)) <= 1:
                runs = spans(roof, g, p, surface)
                if len(runs):
                    run_scores = predict_head(
                        extent_features(runs, roof, g, surface), weights, "extent"
                    )
                    structural = np.flatnonzero(((s == 1) | (s == 2)) & (flat >= 0.5))
                    if len(structural):
                        laser_score = relief.scores(x[structural], weights)[0]
                        agreement = corroboration(p[structural], laser_score, runs, run_scores, g)
                        passed = agreement >= card["spanAgreementCut"]
                        ids = structural[passed]
                        automatic[ids] = True
                        scores_[ids] = np.maximum(scores_[ids], agreement[passed])
                    eligible = run_scores >= card["extentCut"]
                    p = np.concatenate((p, runs[eligible]))
                    scores_ = np.r_[scores_, run_scores[eligible]]
                    flat = np.r_[flat, np.full(np.sum(eligible), np.nan)]
                    automatic = np.r_[automatic, np.ones(np.sum(eligible), bool)]
        accepted = np.flatnonzero(automatic)
        ordering = select(
            p[accepted],
            np.zeros(len(accepted), int),
            scores_[accepted],
            np.ones(len(accepted)),
            [0.0],
            g,
            [q["points"] for q in old] + folds,
        )
        chosen = accepted[ordering]
        if with_heights and len(chosen):
            from .roof_terrace_extents import same_wall

            grid = relief.Relief(surface, roof, g)
            drawn = [q["points"] for q in old]
            unique = []
            for i in chosen:
                if any(same_wall(p[i], q, grid) for q in drawn):
                    continue
                drawn.append(p[i])
                unique.append(i)
            chosen = unique
    extra = []
    for i in chosen:
        extra.append(
            dict(
                id=f"local-step-{len(extra) + 1}",
                kind="terrace-step",
                points=p[i].round(6).tolist(),
                score=round(float(scores_[i]), 4),
                lowSlopeSupport=round(float(flat[i]), 4) if np.isfinite(flat[i]) else None,
                boundaryState="open",
            )
        )
    provenance = dict(version=VERSION, weightsSha256=card["weightsSha256"], evidence="aerial")
    if with_heights:
        provenance.update(
            evidence="aerial and registered heights",
            heightSha256=surface[3]["heightSha256"],
            heightSource=surface[3]["source"],
            cellMetres=surface[2],
        )
    result = {**graph, "terraceModel": provenance}
    return add_boundaries(result, family, roof, g, extra)


def add_boundaries(graph, family, roof, g, extra):
    """Node additional terrace boundaries together with previously accepted sides."""
    if not extra:
        return graph
    result = dict(graph)
    old = graph.get("terraceSteps", [])
    if family == "low-slope":
        combined = old + extra
        coords = np.asarray([q["points"] for q in combined])
        faces, closed = terraces.assemble(
            roof, g, coords, np.array([q["score"] for q in combined]), np.zeros(len(combined))
        )
        boundaries = [LineString(q["points"]) for q in closed]

        def closes_cell(mark):
            edge = LineString(mark["points"])
            return any(edge.hausdorff_distance(other) * g < 0.001 for other in boundaries)

        if len(faces) >= len(graph.get("roofFaces", [])) and all(closes_cell(q) for q in old):
            result["roofFaces"] = faces
            for q in extra:
                if closes_cell(q):
                    q["boundaryState"] = "closed"
            if len(faces) > 1:
                result["layout"] = "Low-slope terraces"
    all_marks = old + extra
    result["terraceSteps"] = all_marks
    result["terraceReview"] = [
        q
        for q in graph.get("terraceReview", [])
        if terraces.distinct(q["points"], [a["points"] for a in all_marks], g)
    ]
    result["faceAudit"] = {
        **graph.get("faceAudit", {}),
        "openTerraceSteps": sum(q["boundaryState"] == "open" for q in extra),
    }
    if family == "low-slope" and len(result["roofFaces"]) > 1:
        result["faceAudit"]["status"] = "segmented"
    return result
