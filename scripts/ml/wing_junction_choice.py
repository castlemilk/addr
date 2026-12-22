"""Read a valley along its own axis and locate both junctions in the original aerial frame."""

import hashlib
import json
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from . import wing_valley_spans as wings
from .intersecting_pitch_evidence import units
from .roof_line_field import _session

VERSION = "wing-junction-choice-v1"
MODEL = Path(__file__).parent / "data/fold-model" / VERSION
ROWS, COLS = 24, 40
ALONG = np.linspace(-0.32, 1.32, COLS, dtype=np.float32)
ACROSS = np.linspace(-1, 1, ROWS, dtype=np.float32)


def axes(paths):
    delta = paths[:, 1] - paths[:, 0]
    length = np.linalg.norm(delta, axis=1).clip(0.25)
    u = delta / length[:, None]
    n = u[:, ::-1] * [-1, 1]
    half = np.clip(0.43 * length, 1.15, 4.5)
    return u, n, length, half


def strips(view, paths):
    """Sample the two pitches, both junctions and the visible continuation beyond each end."""
    u, n, length, half = axes(paths)
    rgb = np.dstack((view.rgb, np.uint8(view.distance > 0) * 255))
    packs = []
    for start in range(0, len(paths), 128):
        s = slice(start, start + 128)
        mid = paths[s, :1] + (u[s] * length[s, None])[:, None] * ALONG[None, :, None]
        xy = mid[:, None] + (n[s] * half[s, None])[:, None, None] * ACROSS[None, :, None, None]
        src = np.ascontiguousarray(
            (xy / view.g - view.origin * view.scale).reshape(-1, COLS, 2), dtype="f4"
        )
        crop = cv2.remap(rgb, src, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        packs.append(crop.reshape(-1, ROWS, COLS, 4))
    return np.concatenate(packs) if packs else np.empty((0, ROWS, COLS, 4), np.uint8)


def offsets(paths, target):
    """Encode longitudinal and transverse movement of each endpoint in the sampling frame."""
    u, n, length, half = axes(paths)
    delta = target - paths
    return np.stack(
        [
            (delta * u[:, None]).sum(2) / length[:, None],
            (delta * n[:, None]).sum(2) / half[:, None],
        ],
        axis=-1,
    )


def adjusted(paths, move):
    u, n, length, half = axes(paths)
    delta = (
        move[:, :, :1] * (u * length[:, None])[:, None]
        + move[:, :, 1:] * (n * half[:, None])[:, None]
    )
    return paths + delta


@cache
def registered():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    if card["version"] != VERSION:
        raise ValueError("Unexpected junction selector version")
    return card, _session(MODEL.with_suffix(".onnx"), card["weights"])


def optical(session, views, paths):
    """Evaluate every distinct pair before competing paths can suppress it."""
    raw = []
    for view in views:
        parts = []
        for i in range(0, len(paths), 112):
            crop = strips(view, paths[i : i + 112])
            image = np.ascontiguousarray(crop.transpose(0, 3, 1, 2), dtype="f4") / 255
            out = session.run(None, {"strip": image})[0].copy()
            out[:, :3] = 1 / (1 + np.exp(-out[:, :3].clip(-25, 25)))
            gray = image[:, :3].mean(1)
            # Is there one continuous crease, and is it actually centred on this bearing?
            central = gray[:, :, 9:31]
            diff = np.abs(central[:, 3:] - central[:, :-3])
            profile = np.median(diff, axis=2)
            centre = profile[:, 8:13].mean(1)
            flank = (profile[:, 3:7].mean(1) + profile[:, 14:18].mean(1)) / 2
            left = central[:, 6:10].mean(1)
            right = central[:, 14:18].mean(1)
            contrast = left - right
            parts.append(
                np.column_stack(
                    (
                        out,
                        centre - flank,
                        abs(contrast.mean(1)),
                        np.minimum(abs(contrast[:, :8].mean(1)), abs(contrast[:, -8:].mean(1))),
                    )
                )
            )
        raw.append(np.concatenate(parts))
    data = np.stack(raw)
    return np.column_stack(
        [data.mean(0), data.min(0)[:, :3], np.abs(data[:, :, 3:7]).mean((0, 2))]
    ).astype("f4")


def refits(paths, photo, views, g):
    """Propose nearby observed junctions at both ends, including ones on a common imaged seam."""
    u, n, length, _ = axes(paths)
    quality = photo[:, 0] * (0.3 + 0.45 * photo[:, 1] + 0.25 * photo[:, 2])
    order = np.argsort(-quality, kind="stable")
    selected = []
    for i in order:
        if selected and wings.pitches.same_branch(paths[i], paths[selected], tolerance=0.42).any():
            continue
        selected.append(i)
        if len(selected) == 28:
            break
    nodes = paths.reshape(-1, 2)
    edges = np.concatenate([wings.image_edges(v, g) for v in views])
    enriched = []
    ancestors = []
    for i in selected:
        p = paths[i]
        suggested = adjusted(p[None], photo[i, 3:7].reshape(1, 2, 2))[0]
        candidates = [suggested]
        if len(edges):
            # An offset roof edge or a chimney must not set the angle of the whole valley.
            mid = (edges - p[0]) @ u[i]
            side = abs((edges - p[0]) @ n[i]).max(1)
            overlap = np.maximum(0, np.minimum(mid.max(1), length[i]) - np.maximum(mid.min(1), 0))
            cosine = abs(axes(edges)[0] @ u[i])
            support = overlap * np.maximum(0, cosine - 0.94) / (0.24 + side)
            good = (cosine > 0.965) & (side < 0.75) & (overlap > np.minimum(1.3, 0.47 * length[i]))
            for k in np.argsort(-support)[:3]:
                if good[k]:
                    a = edges[k, 0]
                    direction = axes(edges[k : k + 1])[0][0]
                    candidates.append(a + ((suggested - a) @ direction)[:, None] * direction)
        for target in candidates:
            # The new stroke must join actual available vertices in the drawing frame.
            d = np.linalg.norm(nodes[:, None] - target, axis=2)
            nearest = nodes[d.argmin(0)]
            allowed = np.linalg.norm(nearest - p, axis=1).max() < min(1.45, 0.28 * length[i] + 0.3)
            if allowed and np.linalg.norm(nearest[1] - nearest[0]) >= 0.78:
                enriched.append(nearest)
                ancestors.append(i)
    if not enriched:
        return wings.EMPTY, np.empty(0, int)
    p = np.asarray(enriched)
    keep = wings.unique(p, 0.13)
    return p[keep], np.asarray(ancestors)[keep]


def inspect_pairs(inputs, graph, views, g, session):
    from shapely import covers, linestrings

    outline, p, ids, base = inputs
    views = (
        [v.with_outline(outline) for v in views]
        if graph.get("eaveKeypoints", {}).get("applied")
        else views
    )
    by_id = {q["id"]: q for q in graph["lines"]}
    known = np.asarray([by_id[k]["points"] for k in ids]).reshape(-1, 2, 2) * g
    original = np.concatenate([p, known])
    photos = optical(session, views, original)
    extra, source = refits(p, photos[: len(p)], views, g)
    if len(extra):
        inside = covers(outline.buffer(0.0005 / g), linestrings(extra / g))
        extra, source = extra[inside], source[inside]
    paths = np.concatenate([p, extra])
    # A duplicate needs only one score. Always preserve existing-line rows for withdrawal checks.
    keep = wings.unique(paths, 0.08)
    paths = paths[keep]
    all_photo = np.concatenate(
        [photos[: len(p)], optical(session, views, extra) if len(extra) else photos[:0]]
    )[keep]
    features = np.concatenate([base[: len(p)], base[source]])[keep]
    return (
        paths,
        np.column_stack([features, all_photo]).astype("f4"),
        np.column_stack([base[len(p) :], photos[len(p) :]]).astype("f4"),
    )


def junction_scores(x, weights, alignment=None):
    matched, precise, correctable = wings.estimates(x, weights).T
    # A high role score alone gives the same answer for both sides of a shadow.
    # Rank by the probability of matching the valley *and* of reaching its two junctions.
    confidence = 0.65 * matched + 0.35 * precise
    placement = 0.55 * precise + 0.25 * matched + 0.20 * (x[:, 59] * x[:, 60]) ** 0.5
    if alignment is not None:
        angle, ends = wings.estimates(x, alignment).T
        placement = 0.38 * angle + 0.38 * ends + 0.24 * placement
    return confidence, placement


def selection(graph, inputs, g, observed, weights, policy, legacy=None, ranking=None):
    outline, original, _, _ = inputs
    paths, xx, prior_x = observed
    card, _ = wings.registered()
    setting = card["policy"][policy["capture"]]
    if legacy is None:
        _, _, offers, prior = wings.choose(inputs, g, wings.field_models()[1])
        legacy = wings.draw(graph, outline, g, offers, prior, setting, card["weights"])
    else:
        prior = legacy[1]
        legacy = legacy[0]
    if policy.get("preservePrevious"):
        return legacy, dict(
            scores=np.zeros(len(paths)), gates=np.ones(len(paths)), paths=paths, review=[]
        )
    base_ids = {q["id"] for q in graph["lines"]}
    prev = [q for q in legacy["lines"] if q["id"] not in base_ids and q["kind"] == "valley"]
    certainty, placement = (
        junction_scores(xx, weights, alignment_forest()) if ranking is None else ranking[:2]
    )
    old_present = np.zeros(len(paths), bool)
    recommendations = []
    direction, _, length, _ = axes(paths)
    for line in prev:
        ref = np.asarray(line["points"]) * g
        unit = units(ref[1] - ref[0])
        endpoints = np.minimum(
            np.linalg.norm(paths - ref, axis=2).max(1),
            np.linalg.norm(paths - ref[::-1], axis=2).max(1),
        )
        lateral = abs((paths - ref[0]) @ (unit[::-1] * [-1, 1])).mean(1)
        near = (
            (endpoints <= np.minimum(1.65, 0.38 * length + 0.15))
            & (lateral < 0.55)
            & (abs(direction @ unit) > 0.94)
        )
        old_present |= near
        if near.any():
            ix = np.flatnonzero(near)
            best = ix[np.argmax(placement[ix] + 0.16 * certainty[ix])]
            recommendations.append(
                dict(
                    parent=line["id"],
                    points=(paths[best] / g).tolist(),
                    score=float(certainty[best]),
                    priorPoints=line["points"],
                )
            )
    gates = np.where(old_present, policy["keep"], policy["add"])
    # Once a crease has sufficient evidence, allow a neighbouring junction on that
    # crease to win on placement. Never transfer across a parallel or branching seam.
    seed = np.flatnonzero(certainty >= gates)
    selected = []
    for i in seed[np.argsort(-certainty[seed], kind="stable")]:
        if selected and wings.pitches.same_branch(paths[i], paths[selected], tolerance=0.38).any():
            continue
        selected.append(i)
        delta = paths - paths[i, 0]
        gap = np.minimum(
            np.linalg.norm(paths - paths[i], axis=2).max(1),
            np.linalg.norm(paths - paths[i, ::-1], axis=2).max(1),
        )
        along = delta @ direction[i]
        overlap = np.minimum(length[i], along.max(1)) - np.maximum(0, along.min(1))
        neighbours = (
            (gap < 1.18)
            & (abs(direction @ direction[i]) > 0.97)
            & ((abs(delta @ (direction[i, ::-1] * [-1, 1]))).mean(1) < 0.31)
            & (overlap > 0.65 * np.minimum(length, length[i]))
        )
        gates[neighbours] = np.minimum(
            gates[neighbours], 0.68 * (policy["keep"] if old_present[i] else policy["add"])
        )
        if len(selected) >= 28:
            break
    if policy.get("visualFloor", 0):
        # The isolated crease classifier must see a pitched join in the photographs.
        # A geometrically plausible pair on a flashing or terrace edge cannot pass by itself.
        seen = np.sqrt(xx[:, 60] * xx[:, 68])
        gates = np.where(seen >= policy["visualFloor"], gates, 2.0)
    eligible = np.flatnonzero(certainty >= gates)
    # All alternatives get a vote. Suppress duplicates only after separately scoring both ends.
    order = eligible[np.argsort(-(placement[eligible] + 0.25 * certainty[eligible]), kind="stable")]
    entries = [
        dict(
            points=(paths[i] / g).tolist(),
            score=float(certainty[i]),
            pairScore=0,
            mate=None,
            junctionEvidence=True,
        )
        for i in order
    ]
    withdraw = policy.get("withdraw", 0)
    if withdraw and len(prior_x):
        keep_prior = junction_scores(prior_x, weights)[0] if ranking is None else ranking[2]
        for i, key in enumerate(inputs[2]):
            if keep_prior[i] < withdraw:
                prior = {**prior, key: -1.0}
    # Existing confirmed junctions, completed faces and terrace barriers are checked at insertion.
    result = wings.draw(
        graph,
        outline,
        g,
        entries,
        prior,
        dict(add=0, pair=2, withdraw=setting["withdraw"]),
        policy.get("weights"),
    )
    if result is not graph:
        result = dict(result)
        audit = result.pop("wingValleySpans")
        result["wingJunctionChoice"] = {**audit, "version": VERSION}
    return result, dict(
        scores=certainty, gates=gates, paths=paths, review=recommendations, previousWings=prev
    )


@cache
def fusion():
    card, _ = registered()
    path = MODEL.with_suffix(".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != card["fusion"]:
        raise ValueError("Unregistered junction-ranking weights")
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


@cache
def alignment_forest():
    card, _ = registered()
    path = MODEL.with_name(MODEL.name + "-alignment.npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != card["alignment"]:
        raise ValueError("Unregistered endpoint alignment weights")
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def revise(graph, roof, g, views):
    if (
        graph.get("wingJunctionChoice")
        or graph.get("confirmedWingCreases")
        or wings.active_outline(graph, roof, g) is None
        or not views
    ):
        return graph
    card, session = registered()
    _, base = wings.registered()
    inputs = wings.observe(graph, roof, g, views, base, wings.field_models()[0])
    if inputs is None:
        return graph
    capture = "single" if len(views) == 1 else "multiple"
    observed = inspect_pairs(inputs, graph, views, g, session)
    result, evidence = selection(
        graph,
        inputs,
        g,
        observed,
        fusion(),
        dict(**card["policy"][capture], capture=capture, weights=card["weights"]),
    )
    return finish(graph, result, evidence, inputs[0], g, views, card)


def finish(base, result, evidence, outline, g, views, card):
    from . import wing_crease_confirmation, wing_crease_fit

    drawing = wing_crease_fit.apply(result, outline, g, views)
    return wing_crease_confirmation.apply(
        drawing,
        base,
        evidence.get("previousWings", []),
        outline,
        g,
        views,
        card.get("confirmedCreases", {}).get("allowPriorRetentionTrial", False),
    )
