"""Resolve one physical valley per eave outlet and preserve supported lengths during a layout change."""

import json

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from . import connected_pitch_model as parent
from .roof_hipped_surface import Observation
from .roof_segment_model import face_data
from .roof_wing_layout_model import valid

VERSION = "connected-pitches-v50-1"
CARD = parent.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
DIGEST = parent.DIGEST


def registered():
    parent.registered()
    card = json.loads(CARD.read_bytes())
    if card["version"] != VERSION or card["sha256"] != dict(
        engine=DIGEST(__file__), weights=DIGEST(WEIGHTS), parent=DIGEST(parent.CARD)
    ):
        raise ValueError("Changed shared-outlet model")
    return card


def features(image, roof, g, paths):
    paths = np.asarray(paths, dtype=float)
    reader = parent.previous.optical.Reader(image, roof, g)
    data, context = reader.inputs(paths)
    prob = parent.previous.optical.probabilities(data, context)
    delta = paths[:, 1] - paths[:, 0]
    length = np.linalg.norm(delta, axis=1).clip(1e-7) * g
    normals = delta[:, ::-1] * [-1, 1] / length[:, None]
    photo = Observation(image, roof, g, None)
    rgb = photo.features(paths[:, 0], paths[:, 1])[0]
    off = [
        photo.features(paths[:, 0] + t * normals, paths[:, 1] + t * normals)[0][:, 0]
        for t in (-0.60, 0.60)
    ]
    return np.column_stack(
        [
            np.log1p(length),
            prob,
            context,
            reader.field.profiles(paths),
            rgb,
            rgb[:, 0] - np.mean(off, axis=0),
        ]
    )


def preserved(earlier, proposed, g):
    new = [LineString(q["points"]) for q in proposed["lines"] if q["kind"] == "valley"]
    for q in earlier["lines"]:
        axis = LineString(q["points"])
        if q["kind"] != "valley" or axis.length * g < 1.3:
            continue
        direction = np.subtract(*q["points"]) / axis.length
        aligned = [
            s.buffer(0.45 / g, cap_style="flat")
            for s in new
            if abs(direction @ np.subtract(*s.coords)) / s.length >= 0.978
        ]
        if not aligned or axis.intersection(unary_union(aligned)).length < 0.82 * axis.length:
            return False
    return True


def outlet_groups(roof, g, graph):
    old = parent.duplicate_eave_lines(roof, g, graph)
    if not old:
        return []
    result = {}
    for q in graph["lines"]:
        if q["id"] not in old and q.get("source") != "aerial valley":
            continue
        for p, other in (q["points"], q["points"][::-1]):
            if roof.boundary.distance(Point(p)) * g <= 0.08:
                result.setdefault(q["id"], (np.asarray(p), np.asarray(other), q))
                break
    groups = []
    for _, (anchor, tip, q) in result.items():
        if q["id"] in old:
            continue
        v = tip - anchor
        group = [q]
        for a, b, o in result.values():
            w = b - a
            if (
                o["id"] in old
                and np.linalg.norm(a - anchor) * g <= 0.12
                and (v @ w) / (np.linalg.norm(v) * np.linalg.norm(w)) > 0.94
            ):
                group.append(o)
        if len(group) > 1:
            groups.append(group)
    return groups


def resolve(image, roof, g, graph, groups, card):
    drop = set()
    weights = parent.head(card["sha256"]["weights"], WEIGHTS)
    for group in groups:
        paths = np.array([q["points"] for q in group])
        score = parent.estimates(features(image, roof, g, paths), weights)[:, 0]
        lengths = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1)
        near = np.flatnonzero(score >= score.max() - card["tieWidth"])
        best = near[np.argmax(lengths[near])]
        drop.update(q["id"] for i, q in enumerate(group) if i != best)
    merged = parent.geometry.dissolve_duplicate_faces(graph, drop, roof, g)
    uncertain = [
        {
            **q,
            "kind": "unclassified",
            "possibleKind": "valley",
            "reviewReason": "alternate alignment at this outlet",
        }
        for q in graph["lines"]
        if q["id"] in drop
    ]
    base = (
        merged
        if merged is not None
        else {**graph, "lines": [q for q in graph["lines"] if q["id"] not in drop]}
    )
    return {**base, "visibleSeams": [*graph.get("visibleSeams", []), *uncertain]}, [
        dict(action="withhold", lineId=k, mergedFaces=merged is not None) for k in sorted(drop)
    ]


def supported_junctions(image, roof, g, options):
    """Only shift a shared vertex when two independently oriented creases support the displacement."""
    if not options:
        return None
    raw = options[0][0]
    family = options[0][2].split()[0]
    fit = next((q for q, _, name in options if name == family + " m fitted"), None)
    if fit is None:
        return raw
    old = np.array([q["points"] for q in raw["lines"]])
    new = np.array([q["points"] for q in fit["lines"]])
    lookup = {tuple(p): v for p, v in zip(old.reshape(-1, 2), new.reshape(-1, 2), strict=True)}
    length = np.linalg.norm(old[:, 1] - old[:, 0], axis=1) * g
    obs = Observation(image, roof, g, None)

    def evidence(p):
        x = obs.features(p[:, 0], p[:, 1])[0]
        return 0.65 * x[:, 0] + 0.35 * x[:, 1]

    initial = evidence(old)
    moved = {}
    for p, dest in lookup.items():
        if np.linalg.norm(dest - p) * g < 0.05 or roof.boundary.distance(Point(p)) * g < 0.08:
            continue
        incidence = (old == p).all(2)
        test = old.copy()
        test[incidence] = dest
        lift = evidence(test) - initial
        keep = incidence.any(1) & (length > 0.8)
        votes = np.flatnonzero(keep & (lift > 0.035))
        unit = (old[votes, 1] - old[votes, 0]) * g / length[votes, None]
        if (
            len(votes) >= 2
            and np.min(np.abs(unit @ unit.T)) < 0.94
            and np.average(lift[keep], weights=length[keep].clip(0.8, 5)) > 0.035
        ):
            moved[p] = dest.tolist()
    if not moved:
        return raw

    def pts(rows):
        return [moved.get(tuple(p), p) for p in rows]

    faces = []
    for i, f in enumerate(raw["roofFaces"]):
        cell = Polygon(pts(f["ring"]), f["holes"])
        if not cell.is_valid or cell.area * g * g < 0.005:
            return raw
        faces.append({**face_data(cell, i, g), "id": f["id"]})
    result = {
        **raw,
        "lines": [{**q, "points": pts(q["points"])} for q in raw["lines"]],
        "roofFaces": faces,
        "apexes": [{**a, "point": pts([a["point"]])[0]} for a in raw["apexes"]],
    }
    return result if valid(result, roof, g) else raw


def decisions(image, roof, g, graph, options, trial, card):
    study = supported_junctions(image, roof, g, options)
    groups = outlet_groups(roof, g, graph)
    if groups:
        auto, actions = resolve(image, roof, g, graph, groups, card)
    elif any(
        q["action"] == "connected pitches" for q in trial["aerialValleyChanges"]
    ) and not preserved(graph, trial, g):
        auto, actions = graph, []
    else:
        auto, actions = trial, trial["aerialValleyChanges"]

    def finish(base, changes, version):
        return {
            **base,
            "source": "aerial",
            "version": version,
            "checkpointSha256": DIGEST(CARD),
            "aerialValleyChanges": changes,
        }

    checked = finish(auto, actions, VERSION)
    if study is None:
        return checked, finish(auto, actions, VERSION + "-study")
    study_graph = {
        **graph,
        **study,
        "lines": [{**line, "source": "pitched layout for review"} for line in study["lines"]],
        "visibleSeams": [],
        "jointLayout": "connected pitches",
        "layout": "Connected pitches",
        "fittedShape": "connected pitches",
        "deferredValleys": 0,
        "faceAudit": {"status": "segmented", "uncertainBoundaries": 0, "openFolds": 0},
    }
    return checked, finish(
        study_graph,
        [dict(action="connected pitches", variant="two supporting directions")],
        VERSION + "-study",
    )


def predict_pair(image, roof, g):
    card = registered()
    graph = parent.previous.predict(image, roof, g)
    options = parent.options(image, roof, g, graph)
    trial = parent.decision(image, roof, g, graph, options, parent.registered())
    return decisions(image, roof, g, graph, options, trial, card)


def predict(image, roof, g):
    return predict_pair(image, roof, g)[0]
