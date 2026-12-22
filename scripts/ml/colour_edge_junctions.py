"""Place a straight drainage edge by reading its two junctions in the source photographs."""

import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
from shapely import covers, distance, linestrings, points
from shapely.affinity import scale
from shapely.geometry import LineString, Point, Polygon

from . import wing_crease_fit as optical
from . import wing_valley_spans as wings
from .intersecting_pitch_evidence import units
from .roof_shape_model import estimates

VERSION = "colour-edge-junctions-v1"
MODEL = Path(__file__).parent / "data/fold-model" / VERSION


def geometry(shape):
    corners, inward, reflex, edges, normals = [], [], [], [], []
    for index, ring in enumerate([shape.exterior, *shape.interiors]):
        q = np.asarray(ring.coords[:-1])
        left = units(np.roll(q, 1, axis=0) - q)
        right = units(np.roll(q, -1, axis=0) - q)
        orientation = (1 if ring.is_ccw else -1) * (-1 if index else 1)
        turn = (left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0]) * orientation
        valid = abs(turn) > 0.30
        corners.extend(q[valid])
        inward.extend((-np.sign(turn)[:, None] * units(left + right))[valid])
        reflex.extend(turn[valid] > 0)
        edges.extend(np.stack([q, np.roll(q, -1, axis=0)], 1))
        normals.extend(right[:, ::-1] * [-orientation, orientation])
    return (
        np.asarray(corners).reshape(-1, 2),
        np.asarray(inward).reshape(-1, 2),
        np.array(reflex, bool),
        np.asarray(edges),
        np.asarray(normals),
    )


def lighting(reader, edges, normals):
    """Estimate the lighting of outward-facing planes from strips just inside long eaves."""
    length = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
    t = np.linspace(0.20, 0.80, 7)
    mid = edges[:, :1] + t[None, :, None] * (edges[:, 1:] - edges[:, :1])
    xy = (
        mid[:, :, None] + normals[:, None, None] * np.array([0.45, 0.85, 1.30])[None, None, :, None]
    )
    lum = np.median(optical.sample(reader, xy)[..., 0], axis=(1, 2))
    weight = np.minimum(length, 12) * (length > 1.8)
    A = np.column_stack([np.ones(len(edges)), -normals])
    coef = np.linalg.solve((A.T * weight) @ A + np.diag([0.01, 1.5, 1.5]), A.T @ (weight * lum))
    return coef[1:].clip(-65, 65)


class Evidence:
    def __init__(self, outline, g, views):
        self.shape = scale(outline, xfact=g, yfact=g, origin=(0, 0))
        simple = self.shape.simplify(0.22, preserve_topology=True)
        self.corners, self.inward, self.reflex, edges, normals = geometry(simple)
        self.readers = [optical.frame(v) for v in views]
        self.light = [lighting(r, edges, normals) for r in self.readers]

    def orient(self, p):
        """The outlet is the end closest to an inward corner, or otherwise the eave."""
        ends = p.reshape(-1, 2)
        border = distance(self.shape.boundary, points(ends)).reshape(-1, 2)

        def nearest(select):
            if not select.any():
                return np.full(border.shape, 32.0), np.zeros_like(p)
            q = self.corners[select]
            d = np.linalg.norm(ends[:, None] - q, axis=2)
            i = d.argmin(1)
            return d[np.arange(len(d)), i].reshape(-1, 2), self.inward[select][i].reshape(-1, 2, 2)

        notch, bisector = nearest(self.reflex)
        convex, _ = nearest(~self.reflex)
        cost = np.minimum(notch, 1.6 + border) + 0.12 * np.minimum(5, notch)
        reverse = (cost[:, 1] < cost[:, 0]) | (
            (cost[:, 1] == cost[:, 0])
            & ((p[:, 1, 0] < p[:, 0, 0]) | ((p[:, 1, 0] == p[:, 0, 0]) & (p[:, 1, 1] < p[:, 0, 1])))
        )
        index = np.where(reverse[:, None], [1, 0], [0, 1])
        row = np.arange(len(p))[:, None]
        q = p[row, index]
        u = units(q[:, 1] - q[:, 0])
        align = (bisector[row, index] * np.stack([u, -u], axis=1)).sum(2)
        geom = np.column_stack(
            [
                border[row, index],
                notch[row, index],
                convex[row, index],
                align,
                np.linalg.norm(q[:, 1] - q[:, 0], axis=1),
                np.full(len(p), self.reflex.sum()),
                np.full(len(p), self.shape.area / self.shape.convex_hull.area),
            ]
        )
        return q, geom.clip(-32, 32), reverse

    def describe(self, paths):
        blocks = []
        for start in range(0, len(paths), 96):
            q, geom, _ = self.orient(paths[start : start + 96])
            captures = np.stack(
                [appearance(q, r, light) for r, light in zip(self.readers, self.light, strict=True)]
            )
            # A second photograph can expose a cast shadow that moved between captures.
            blocks.append(np.column_stack([geom, captures.mean(0), captures.min(0)]))
        return np.concatenate(blocks).astype("f4")

    def corner_spans(self, nodes):
        """Join a re-entrant eave to a plausible imaged meeting of the two pitches."""
        parts = []
        for start, axis in zip(self.corners[self.reflex], self.inward[self.reflex], strict=True):
            d = nodes - start
            size = np.linalg.norm(d, axis=1)
            agreement = units(d) @ axis
            ok = (size > 0.85) & (size < 18) & (agreement > 0.71)
            tail = nodes[ok]
            if len(tail):
                parts.append(np.stack([np.broadcast_to(start, tail.shape), tail], 1))
        if not parts:
            return wings.EMPTY
        p = np.concatenate(parts)
        p = p[wings.unique(p, 0.21)]
        return p[covers(self.shape.buffer(0.002), linestrings(p))]


def appearance(q, reader, light):
    u = units(q[:, 1] - q[:, 0])
    n = u[:, ::-1] * [-1, 1]
    size = np.linalg.norm(q[:, 1] - q[:, 0], axis=1)
    stations = q[:, :1] + np.linspace(0.08, 0.92, 19)[None, :, None] * (q[:, 1:] - q[:, :1])
    offsets = np.array([-0.82, -0.44, -0.22, -0.09, 0, 0.09, 0.22, 0.44, 0.82])
    samples = optical.sample(
        reader, stations[:, :, None] + n[:, None, None] * offsets[None, None, :, None]
    )
    narrow = samples[:, :, 6] - samples[:, :, 2]
    wide = samples[:, :, 7] - samples[:, :, 1]
    hue = units(np.median(wide, axis=1))
    signed = (narrow * hue[:, None]).sum(2)
    flank = (
        np.linalg.norm(samples[:, :, 8] - samples[:, :, 7], axis=2)
        + np.linalg.norm(samples[:, :, 1] - samples[:, :, 0], axis=2)
    ) / 2
    lum = samples[:, :, :, 0]
    groove = np.minimum(lum[:, :, 2], lum[:, :, 6]) - lum[:, :, 4]
    expected_light = n @ light
    cols = [np.quantile(signed, t, axis=1) for t in (0.15, 0.50, 0.82)]
    cols.extend(
        [
            np.median(signed - flank, 1),
            np.median(groove, 1),
            (groove > 3).mean(1),
            np.median(wide[:, :, 0], 1) * expected_light / 35,
            np.sign(expected_light) * np.median(narrow[:, :, 0], 1),
            abs(expected_light),
            np.linalg.norm(np.median(wide[:, :, 1:], axis=1), axis=1),
            np.median(flank, 1),
            np.mean(np.std(lum[:, :, [1, 7]], axis=1), axis=1),
        ]
    )
    for j, direction, section in ((0, u, signed[:, :5]), (1, -u, signed[:, -5:])):
        # Look across each tip at the *same* two surfaces, before and beyond the proposed end.
        along = np.array([-0.90, -0.55, -0.26, -0.10, 0.12, 0.30, 0.52, 0.84])
        xy = (
            q[:, j, None, None]
            + direction[:, None, None]
            * (np.minimum(1, size / 2.4)[:, None] * along)[:, :, None, None]
            + n[:, None, None] * np.array([-0.42, -0.19, 0.19, 0.42])[None, None, :, None]
        )
        v = optical.sample(reader, xy)
        sides = np.stack([v[:, :, :2].mean(2), v[:, :, 2:].mean(2)], 2)
        diff = sides[:, :, 1] - sides[:, :, 0]
        before = sides[:, 1:4].mean(1)
        after = sides[:, 4:7].mean(1)
        change = np.linalg.norm(after - before, axis=2)
        contrast = (diff * hue[:, None]).sum(2)
        cols.extend(
            [
                section.mean(1),
                section.min(1),
                change.min(1),
                change.max(1),
                contrast[:, 4:7].mean(1),
                contrast[:, 1:4].mean(1),
                contrast[:, 4:7].mean(1) - contrast[:, 1:4].mean(1),
                np.linalg.norm(sides[:, 4] - sides[:, 7], axis=2).mean(1),
                np.linalg.norm(sides[:, 0] - sides[:, 3], axis=2).mean(1),
            ]
        )
    return np.column_stack(cols)


@cache
def registered():
    card = json.loads(MODEL.with_suffix(".json").read_text())
    path = MODEL.with_suffix(".npz")
    if (
        card["version"] != VERSION
        or hashlib.sha256(path.read_bytes()).hexdigest() != card["weights"]
    ):
        raise ValueError("Colour-edge junction weights differ from the registered model")
    with np.load(path, allow_pickle=False) as f:
        return card, dict(f)


def branches(graph):
    return {q["id"]: q for q in graph["lines"] if q["kind"] == "valley" and len(q["points"]) == 2}


def strength(pred):
    role, match, outlet, head, both, supported = pred.T
    return (
        0.20 * role
        + 0.34 * match
        + 0.20 * np.minimum(outlet, head)
        + 0.12 * both
        + 0.14 * supported
    )


def earlier(graph, inputs, g, views, observed=None, legacy=None, ranking=None):
    """Replay the published trial exactly; its retained and withheld spans are separate seeds."""
    from . import wing_junction_choice as choice

    capture = "single" if len(views) == 1 else "multiple"
    card, session = choice.registered()
    if legacy is None:
        setting, _ = wings.registered()
        outline, _, entries, prior = wings.choose(inputs, g, wings.field_models()[1])
        legacy = (
            wings.draw(
                graph, outline, g, entries, prior, setting["policy"][capture], setting["weights"]
            ),
            prior,
        )
    if observed is None:
        observed = choice.inspect_pairs(inputs, graph, views, g, session)
    old, evidence = choice.selection(
        graph,
        inputs,
        g,
        observed,
        choice.fusion(),
        dict(**card["policy"][capture], capture=capture, weights=card["weights"]),
        legacy=legacy,
        ranking=ranking,
    )
    result = choice.finish(graph, old, evidence, inputs[0], g, views, card)
    return result, legacy[0], observed[0]


def fit_pair(seed, ctx, forest, anchored):
    """Rank the two stops as one straight edge, then admit using independent valley-role evidence."""
    from .wing_crease_agreement import optical_score

    paths, x = optical.alternatives(seed, ctx.readers, ctx.shape)
    if not len(paths):
        if not ctx.shape.buffer(0.002).covers(linestrings(seed[None])[0]):
            return []
        paths = seed[None]
        colour = np.zeros(1)
    else:
        colour = optical_score(x)
    good = np.ones(len(paths), bool)
    if len(anchored):
        joined = np.linalg.norm(seed[:, None] - anchored, axis=2) <= 0.18
        moved = np.linalg.norm(paths[:, :, None] - anchored, axis=3) > 0.25
        good &= ~(moved & joined[None]).any((1, 2))
    if not good.any():
        return []
    paths, colour = paths[good], colour[good]
    preds = estimates(ctx.describe(paths), forest)
    both = np.minimum(preds[:, 2], preds[:, 3])
    # Optical continuity picks a bearing. A single very strong end cannot compensate
    # for an unsupported stop at the opposite end.
    edge = (colour - colour.max()) / max(10.0, np.ptp(colour))
    placement = (
        0.41 * both + 0.24 * preds[:, 4] + 0.18 * preds[:, 1] + 0.17 * preds[:, 5] + 0.40 * edge
    )
    base = int(placement.argmax())
    colour_best = int(colour.argmax())
    approved = [base]
    # Prefer the unmodified optical bearing when its two stops independently fit the
    # learned junctions. Both bounds are in ground metres across any capture scale.
    if np.linalg.norm(paths[base] - paths[colour_best], axis=1).max() <= 0.58 and min(
        preds[colour_best, 2:4]
    ) + 0.055 >= min(preds[base, 2:4]):
        approved.insert(0, colour_best)
    # Preserve the original pair as a fallback where a nearby optical fit would break a junction.
    original = np.flatnonzero(np.linalg.norm(paths - seed, axis=2).max(1) < 0.03)
    if len(original):
        approved.append(int(original[0]))
    confidence = strength(preds)
    return [
        dict(
            path=paths[j].tolist(),
            confidence=float(confidence[j]),
            stops=preds[j, 2:4].tolist(),
            colour=float(colour[j]),
        )
        for j in dict.fromkeys(approved)
    ]


def proposals(graph, before, legacy, paths, outline, g, views, forest):
    ctx = Evidence(outline, g, views)
    parent, last = branches(graph), branches(before)
    independently_fitted = {
        c["line"]
        for k in ("wingCreaseFit", "confirmedWingCreases")
        for c in before.get(k, {}).get("changes", [])
    }
    antecedents = {c["parent"] for c in before.get("confirmedWingCreases", {}).get("changes", [])}
    seeds, origins = [], []
    for src, default_origin in ((branches(legacy), "wing"), (last, "previous")):
        for key, q in src.items():
            if key in parent or wings.protected(q):
                continue
            origin = (
                "corroborated"
                if key in antecedents or key in independently_fitted
                else default_origin
            )
            seed = np.array(q["points"]) * g
            duplicate = next(
                (
                    i
                    for i, a in enumerate(seeds)
                    if np.allclose(seed, a) or np.allclose(seed[::-1], a)
                ),
                None,
            )
            if duplicate is None:
                seeds.append(seed)
                origins.append(origin)
            elif origin in ("previous", "corroborated"):
                origins[duplicate] = origin
    # Existing published branches and rejected new wing hypotheses get a colour refit.
    # Other scene geometry contributes join points while its surveyed labels stay outside inference.
    img_edges = np.concatenate([wings.image_edges(v, g) for v in views])
    known = [
        np.asarray(q["points"])[[0, -1]] * g
        for q in graph["lines"]
        if len(q.get("points", [])) >= 2
    ]
    nodes = np.concatenate([img_edges.reshape(-1, 2), np.asarray(known).reshape(-1, 2)])
    p = np.concatenate([paths, ctx.corner_spans(nodes)])
    p = p[wings.unique(p, 0.14)]
    if len(p):
        scores = strength(estimates(ctx.describe(p), forest))
        chosen = []
        hard = [
            np.asarray(q["points"])[[0, -1]] * g
            for q in graph["lines"]
            if q["kind"] != "valley" or wings.protected(q)
        ]
        for i in np.argsort(-scores, kind="stable"):
            if len(chosen) >= 7 or scores[i] < 0.11:
                break
            if hard and wings.pitches.same_branch(p[i], hard, tolerance=0.30).any():
                continue
            if seeds and wings.pitches.same_branch(p[i], seeds, tolerance=0.33).any():
                continue
            chosen.append(i)
            seeds.append(p[i])
            origins.append("candidate")
    fixed = (
        np.array(
            [q["points"] for q in graph["lines"] if wings.protected(q) and len(q["points"]) == 2]
        ).reshape(-1, 2)
        * g
    )
    groups = []
    for seed, origin in zip(seeds, origins, strict=True):
        fits = fit_pair(seed, ctx, forest, fixed)
        if fits:
            groups.append(dict(origin=origin, fits=fits))
    # Classify the actual fitted stroke, across both source photographs when available.
    current = list(parent.values())
    old_paths = np.array([q["points"] for q in current]).reshape(-1, 2, 2) * g
    old_strength = strength(estimates(ctx.describe(old_paths), forest)) if current else []
    fits = [a for group in groups for a in group["fits"]]
    for a in fits:
        peers = np.flatnonzero(wings.pitches.same_branch(np.array(a["path"]), old_paths))
        if len(peers) == 1:
            i = peers[0]
            if not wings.protected(current[i]) and a["confidence"] >= old_strength[i] + 0.055:
                a["refit"] = current[i]["id"]
    if fits:
        from . import wing_junction_choice as choice

        all_paths = np.array([a["path"] for a in fits])
        strip = choice.optical(choice.registered()[1], views, all_paths)
        features = ctx.describe(all_paths)
        geom = features[:, :11]
        inferred = estimates(features, forest)
        lighting_agreement = features[:, [11, 12, 14, 15, 17, 18, 22, 29, 31, 38, 41]]
        for i, a in enumerate(fits):
            a["features"] = (
                np.r_[
                    inferred[i],
                    geom[i],
                    lighting_agreement[i],
                    strip[i, [0, 1, 2, 7, 8, 9, 10, 11, 12]],
                    a["colour"],
                    len(views),
                ]
                .astype("f4")
                .tolist()
            )
    return dict(offers=groups)


def open_internal(graph, outline, g, offer):
    """Record two visible internal junctions in their owning face without inventing a subdivision."""
    from .intersecting_pitch_valleys import key_for

    path = np.array(offer["points"])
    line = LineString(path)
    if not outline.buffer(0.0005 / g).covers(line) or wings.pitches.conflicts(
        path, [*graph["lines"], *graph.get("terraceSteps", [])], g
    ):
        return None
    barriers = [LineString(q["points"]) for q in graph["lines"] if q.get("inferredFromJunctions")]
    barriers += [
        LineString(c["observedSide"])
        for c in graph.get("valleyContactCheck", {}).get("checks", [])
        if c.get("decision") == "withheld" and c.get("observedSide")
    ]
    occupied = [
        np.asarray(q["points"])[[0, -1]] * g
        for q in [*graph["lines"], *graph.get("terraceSteps", [])]
    ]
    if (
        wings.pitches.same_branch(path * g, occupied).any()
        or any(line.distance(b) * g < 0.40 for b in barriers)
        or any(line.intersects(Polygon(a["ring"])) for a in graph.get("roofAttachments", []))
    ):
        return None
    for face in graph.get("roofFaces", []):
        cell = Polygon(face["ring"], face.get("holes", []))
        # A boundary-to-boundary cut belongs to the ordinary face splitter.
        if (
            not cell.buffer(0.04 / g).covers(line)
            or max(cell.boundary.distance(Point(pt)) for pt in path) * g < 0.42
            or cell.boundary.distance(line.interpolate(0.5, normalized=True)) * g < 0.28
        ):
            continue
        new = dict(
            id="colour-junction-" + key_for(path),
            kind="valley",
            source="aerial wing valley",
            openInFace=face["id"],
            score=round(offer["score"], 4),
            points=path.round(6).tolist(),
        )
        audit = graph.get("faceAudit", {})
        return {
            **graph,
            "status": "partial_trace",
            "lines": [*graph["lines"], new],
            "roofFaces": [
                {**f, "subdivisionPending": True} if f["id"] == face["id"] else f
                for f in graph["roofFaces"]
            ],
            "faceAudit": {
                **audit,
                "status": "needs review",
                "openFolds": audit.get("openFolds", 0) + 1,
            },
        }
    return None


def role_context(graph):
    form = graph.get("roofForm", {})
    scores = form.get("scores", {})
    return [scores.get(k, 0) for k in ("low", "mixed", "pitched")] + [
        form.get("lowReliefSupport", 0),
        len(graph.get("terraceSteps", [])),
        len(graph.get("roofFaces", [])),
        sum(q["kind"] == "ridge" for q in graph["lines"]),
        sum(q["kind"] == "hip" for q in graph["lines"]),
        graph.get("faceAudit", {}).get("status") == "needs review",
    ]


def role_row(a, group, context):
    return [
        *a["features"],
        *context,
        group["origin"] in ("previous", "corroborated"),
        group["origin"] == "wing",
    ]


def calibrate_proposals(proposal, forest, graph):
    groups = proposal["offers"]
    all_fits = [a for group in groups for a in group["fits"]]
    if not all_fits:
        return proposal
    context = role_context(graph)
    x = np.asarray([role_row(a, group, context) for group in groups for a in group["fits"]])
    pred = estimates(x, forest)
    cursor = 0
    scored = []
    for group in groups:
        fits = []
        for a in group["fits"]:
            role, length, ends = pred[cursor]
            # Keep the learned two-stop placement decision within a branch. This check
            # separately decides whether that colour boundary is a drainage line at all.
            fits.append({**a, "role": float(0.62 * role + 0.27 * length + 0.11 * ends)})
            cursor += 1
        scored.append({**group, "fits": fits})
    return {**proposal, "offers": scored}


@cache
def role_weights():
    card = registered()[0]
    path = MODEL.with_name(VERSION + "-role.npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != card["roleWeights"]:
        raise ValueError("Colour-edge role weights differ")
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def refit_existing(graph, outline, g, target, proposal):
    """Move a valley's two vertices and all their incident faces as a single reversible edit."""
    from shapely.ops import nearest_points

    from .roof_crest_contacts import move_graph
    from .roof_shape_model import valid_layout

    old = branches(graph).get(target)
    if old is None or wings.protected(old):
        return None
    source = np.asarray(old["points"]) * g
    new = min(
        (proposal, proposal[::-1]), key=lambda p: np.linalg.norm(p - source, axis=1).max()
    ).copy()
    size = np.linalg.norm(source[1] - source[0])
    shift = np.linalg.norm(new - source, axis=1)
    if shift.max() < 0.12 or shift.max() > min(1.65, 0.42 * size):
        return None
    corners, _, _, _, _ = geometry(outline.simplify(0.15 / g))
    attached = [LineString(q["points"]) for q in graph["lines"] if q["id"] != target]
    for j in (0, 1):
        pt = Point(source[j] / g)
        if any(fold.distance(pt) * g < 0.035 for fold in attached):
            # This experiment has photographic evidence for the valley alone. An established
            # junction with another fold is an anchor for the straight segment.
            if shift[j] > 0.45:
                return None
            new[j] = source[j]
            continue
        if len(corners) and (np.linalg.norm(corners * g - source[j], axis=1) < 0.055).any():
            if shift[j] > 0.45:
                return None
            new[j] = source[j]
        elif outline.boundary.distance(pt) * g < 0.035:
            fixed = np.asarray(nearest_points(outline.boundary, Point(new[j] / g))[0].coords[0]) * g
            if np.linalg.norm(new[j] - fixed) > 0.35:
                return None
            new[j] = fixed
    if np.linalg.norm(new - source, axis=1).max() < 0.10:
        return None
    trial = move_graph(graph, outline, g, source, list(zip(source, new, strict=True)))
    if trial is None:
        return None
    for left, right in zip(graph["lines"], trial["lines"], strict=True):
        if left["id"] != target and left["points"] != right["points"]:
            return None
    revised = LineString(new / g)
    if (
        any(revised.intersects(Polygon(q["ring"])) for q in graph.get("roofAttachments", []))
        or wings.pitches.conflicts(new / g, graph.get("terraceSteps", []), g)
        or any(
            revised.distance(LineString(c["observedSide"])) * g < 0.40
            for c in graph.get("valleyContactCheck", {}).get("checks", [])
            if c.get("decision") == "withheld" and c.get("observedSide")
        )
    ):
        return None
    bound = [s for q in trial["lines"] for s in q.get("faceSpans", [q]) if s.get("faces")]
    if bound and not valid_layout({**trial, "lines": bound}, outline, g):
        return None
    return trial


def revise(graph, roof, g, views):
    if (
        graph.get("colourEdgeJunctions")
        or not views
        or wings.active_outline(graph, roof, g) is None
    ):
        return graph
    inputs = wings.observe(graph, roof, g, views, wings.registered()[1], wings.field_models()[0])
    if inputs is None:
        return graph
    before, legacy, paths = earlier(graph, inputs, g, views)
    card, forest = registered()
    setting = card["policy"]["single" if len(views) == 1 else "multiple"]
    proposal = (
        dict(offers=[])
        if setting.get("preservePrevious")
        else proposals(graph, before, legacy, paths, inputs[0], g, views, forest)
    )
    return finish(graph, before, legacy, inputs[0], g, views, proposal, card, forest)


def finish(graph, before, legacy, outline, g, views, proposal, card, forest):
    from . import colour_edge_competitors, colour_edge_refit

    capture = "single" if len(views) == 1 else "multiple"
    setting = card["policy"][capture]
    drawing = before
    if not setting.get("preservePrevious"):
        plan = calibrate_proposals(proposal, role_weights(), graph)
        comparison = colour_edge_competitors.evidence(
            graph, before, plan, outline, g, views, colour_edge_competitors.registered()
        )
        drawing = colour_edge_competitors.draw(
            graph, before, outline, g, comparison, setting, card["weights"]
        )
    drawing = colour_edge_refit.resolve(
        drawing,
        before,
        legacy,
        outline,
        g,
        views,
        forest,
        colour_edge_refit.registered(),
        card["placementCut"],
    )
    if drawing is not graph and "colourEdgeJunctions" not in drawing:
        drawing = {
            **drawing,
            "colourEdgeJunctions": dict(version=VERSION, weightsSha256=card["weights"], changes=[]),
        }
    return drawing
