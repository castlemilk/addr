"""Select complete, photo-supported pitch networks on roofs with re-entrant eaves."""

import json
from dataclasses import replace
from functools import lru_cache

import numpy as np
from shapely.geometry import Point

from . import connected_pitch_branches as drainage
from . import connected_pitch_geometry as geometry
from . import native_valley_model as previous
from .roof_hipped_surface import KINDS, Observation
from .roof_junction_completion import proximity
from .roof_shape_model import estimates

VERSION = "connected-pitches-v50"
CARD = previous.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
BRANCH_WEIGHTS = CARD.with_name("connected-pitch-branches-v50.npz")
DIGEST = previous.DIGEST


def signature():
    return dict(
        engine=DIGEST(__file__),
        geometry=DIGEST(geometry.__file__),
        parent=DIGEST(previous.CARD),
        weights=DIGEST(WEIGHTS),
        branches=DIGEST(drainage.__file__),
        branchWeights=DIGEST(BRANCH_WEIGHTS),
    )


def registered():
    previous.registered()
    card = json.loads(CARD.read_bytes())
    if card["version"] != VERSION or card["sha256"] != signature():
        raise ValueError("Connected pitch model registration changed")
    return card


@lru_cache(maxsize=4)
def head(sha, path=WEIGHTS):
    if sha != DIGEST(path):
        raise ValueError("Changed connected pitch model weights")
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f}


def characteristics(roof, g, graph, layout, photo, reader):
    paths = layout.xy[layout.edges]
    size = np.linalg.norm(np.diff(paths, axis=1)[:, 0], axis=1) * g
    role = np.asarray(layout.kinds)
    d = paths[:, 1] - paths[:, 0]
    normal = d[:, ::-1] * [-1, 1] / np.maximum(1e-9, size[:, None])
    exact = photo.features(paths[:, 0], paths[:, 1])[0]
    offset = [
        photo.features(paths[:, 0] + a * normal, paths[:, 1] + a * normal)[0][:, 0]
        for a in (-0.70, 0.70)
    ]
    response = exact[:, 0] - np.mean(offset, axis=0)
    x, context = reader.inputs(paths)
    prob = previous.optical.probabilities(x, context)
    slopes = reader.field.profiles(paths)
    prev = {k: [s["points"] for s in graph["lines"] if s["kind"] == k] for k in KINDS}
    outline = np.asarray([r[0] for r in layout.rim])
    sides = np.roll(outline, -1, axis=0) - outline
    length = np.linalg.norm(sides, axis=1) * g
    angle = np.arctan2(sides[:, 1], sides[:, 0])
    turns = np.angle(np.exp(1j * (angle - np.roll(angle, 1))))
    x = [
        np.log1p(roof.area * g**2),
        roof.area / roof.convex_hull.area,
        len(outline),
        np.sum(turns < -0.35),
        np.mean(abs(turns) < 0.40),
        abs(np.average(np.exp(4j * angle), weights=length)),
        np.median(length),
        g,
        reader.fit,
        np.linalg.norm(reader.light),
        len(graph["roofFaces"]),
    ]
    values = np.column_stack([exact[:, :3], response, prob[:, 1:3], slopes[:, [3, 7, 11, 12, 14]]])
    for k in KINDS:
        sel = (role == k) & (size > 0.65)
        pts = paths[sel]
        weight = size[sel].clip(0.75, 8)
        prior = np.asarray(prev[k]).reshape(-1, 2, 2)
        x.extend(
            [
                len(pts),
                len(prior),
                weight.sum(),
                np.linalg.norm(np.diff(prior, axis=1), axis=2).sum() * g,
            ]
        )
        x.extend(
            [
                proximity(prior, pts, g).mean() if len(prior) else 0.0,
                np.average(proximity(pts, prior, g), weights=weight) if len(pts) else 0.0,
            ]
        )
        x.extend(
            np.average(values[sel], weights=weight, axis=0)
            if len(pts)
            else np.zeros(values.shape[1])
        )
        x.extend(np.quantile(values[sel, 3], [0.20, 0.80]) if len(pts) else [0.0, 0.0])
    return np.asarray(x, dtype=np.float32)


def options(image, roof, g, graph):
    photo = reader = None
    seen = set()
    result = []
    for tol in (0.07, 0.34):
        layout = geometry.connected_layout(roof, g, tol)
        if layout is None:
            continue
        key = tuple(tuple(r[0]) for r in layout.rim)
        if key in seen:
            continue
        seen.add(key)
        candidate = geometry.drawing(layout, g, roof)
        if candidate is None or not any(k == "valley" for k in layout.kinds):
            continue
        if photo is None:
            photo = Observation(image, roof, g, None)
            reader = previous.optical.Reader(image, roof, g)
        features = characteristics(roof, g, graph, layout, photo, reader)
        result.append((candidate, features, str(tol) + " m eaves"))
        # Move junctions jointly, retaining each incident crease. The unshifted alternative
        # stays eligible when a low-contrast photograph pulls a vertex towards a shadow.
        fitted = replace(layout, xy=layout.xy + 0.60 * (photo.fit(layout) - layout.xy))
        if np.linalg.norm(fitted.xy - layout.xy, axis=1).max() * g > 0.08:
            refined = geometry.drawing(fitted, g, roof)
            if refined is not None:
                result.append(
                    (
                        refined,
                        characteristics(roof, g, graph, fitted, photo, reader),
                        str(tol) + " m fitted",
                    )
                )
    return result


def duplicate_eave_lines(roof, g, graph):
    """A newly selected v49.1 valley and its older alternative can drain to the same narrow eave notch."""
    rows = [q for q in graph["lines"] if q["kind"] == "valley"]
    duplicates = set()
    for q in rows:
        if q.get("source") != "aerial valley":
            continue
        for start, tip in (q["points"], q["points"][::-1]):
            if roof.boundary.distance(Point(start)) * g > 0.08:
                continue
            v = np.subtract(tip, start) * g
            lv = np.linalg.norm(v)
            for prior in rows:
                if prior is q or prior.get("source") == "aerial valley":
                    continue
                for a, b in (prior["points"], prior["points"][::-1]):
                    if np.linalg.norm(np.subtract(a, start)) * g > 0.12:
                        continue
                    w = np.subtract(b, a) * g
                    lw = np.linalg.norm(w)
                    if (
                        min(lv, lw) > 1.3
                        and min(lv, lw) > 0.68 * max(lv, lw)
                        and (v @ w) / (lv * lw) > 0.94
                    ):
                        duplicates.add(prior["id"])
    return duplicates


def release_value(pred):
    # Predicted changes in measured matches, spurious strokes and surveyed length.
    valley_hit, valley_false, valley_m, other_hit, other_false = np.asarray(pred).T
    return (
        3.2 * valley_hit
        - 1.7 * valley_false
        + 0.14 * valley_m
        + 0.6 * other_hit
        - 0.32 * other_false
    )


def choose(graph, roof, g, candidates, policy, weights):
    if candidates:
        scores = release_value(estimates([x for _, x, _ in candidates], weights))
        best = int(np.argmax(scores))
        if scores[best] >= policy["minScore"]:
            drawing, _, variant = candidates[best]
            lines = [{**q, "source": "connected pitch model"} for q in drawing["lines"]]
            return {
                **graph,
                **drawing,
                "lines": lines,
                "visibleSeams": [],
                "jointLayout": "connected pitches",
                "layout": "Connected pitches",
                "fittedShape": "connected pitches",
                "faceAudit": {"status": "segmented", "uncertainBoundaries": 0, "openFolds": 0},
                "deferredValleys": 0,
            }, [dict(action="connected pitches", variant=variant)]
    duplicates = duplicate_eave_lines(roof, g, graph) if policy["resolveDuplicate"] else set()
    if not duplicates:
        return graph, []
    uncertain = [
        {
            **q,
            "kind": "unclassified",
            "possibleKind": "valley",
            "reviewReason": "competing line at one eave outlet",
        }
        for q in graph["lines"]
        if q["id"] in duplicates
    ]
    joined = geometry.dissolve_duplicate_faces(graph, duplicates, roof, g)
    return {
        **(joined if joined is not None else graph),
        "lines": joined["lines"]
        if joined is not None
        else [q for q in graph["lines"] if q["id"] not in duplicates],
        "visibleSeams": [*graph.get("visibleSeams", []), *uncertain],
    }, [
        dict(action="withhold", lineId=k, mergedFaces=joined is not None)
        for k in sorted(duplicates)
    ]


def decision(image, roof, g, graph, candidates, card, inspect_layout=False):
    policy = card["policy"]
    if inspect_layout and candidates:
        # Use the finest valid eaves for this explicitly requested study of short returns.
        family = candidates[0][2].split()[0]
        candidates = [c for c in candidates if c[2].split()[0] == family]
        policy = {**policy, "minScore": -1e9}
    result, changes = choose(graph, roof, g, candidates, policy, head(card["sha256"]["weights"]))
    if not changes and not inspect_layout and policy["branchCut"] is not None:
        rows = drainage.branches(image, roof, g, graph, candidates)
        result, changes = drainage.draw(
            graph, rows, head(card["sha256"]["branchWeights"], BRANCH_WEIGHTS), policy["branchCut"]
        )
    return {
        **result,
        "aerialValleyChanges": changes,
        "version": VERSION + "-study" if inspect_layout else VERSION,
        "source": "aerial",
        "checkpointSha256": DIGEST(CARD),
    }


def revise(image, roof, g, graph, *, inspect_layout=False):
    return decision(
        image, roof, g, graph, options(image, roof, g, graph), registered(), inspect_layout
    )


def predict(image, roof, g):
    return revise(image, roof, g, previous.predict(image, roof, g))
