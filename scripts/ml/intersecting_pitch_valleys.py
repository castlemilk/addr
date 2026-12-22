"""Resolve a smaller wing against the main pitch using eaves and photographed junctions."""

import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

from . import intersecting_pitch_evidence as evidence
from .connected_pitch_geometry import dissolve_duplicate_faces
from .roof_shape_model import estimates
from .roof_wing_channel_geometry import key_for, split_channel

VERSION = "intersecting-pitch-valleys-v1"
BASE = Path(__file__).parent / "data/fold-model" / VERSION


@cache
def registered():
    card = json.loads(BASE.with_suffix(".json").read_bytes())
    weight = BASE.with_suffix(".npz")
    if hashlib.sha256(weight.read_bytes()).hexdigest() != card["weightsSha256"]:
        raise ValueError("Unregistered valley weights")
    with np.load(weight, allow_pickle=False) as z:
        return card, dict(z)


def same_branch(path, peers, tolerance=0.45):
    """Collinear overlap, or two proposals leaving the same corner along the same ray."""
    p = np.asarray(peers, float).reshape(-1, 2, 2)
    if not len(p):
        return np.zeros(0, bool)
    u = evidence.units(path[1] - path[0])
    delta = p - path[0]
    off = abs(evidence.cross(delta, u)).mean(1)
    along = delta @ u
    reach = np.linalg.norm(path[1] - path[0])
    size = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
    overlap = np.minimum(reach, along.max(1)) - np.maximum(0, along.min(1))
    aligned = abs(evidence.units(p[:, 1] - p[:, 0]) @ u) > 0.95
    return aligned & (off < tolerance) & (overlap > 0.38 * np.minimum(size, reach))


def shortlist(paths, scores, floor, max_count=6):
    selected = []
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < floor or len(selected) == max_count:
            break
        if not same_branch(paths[i], paths[selected]).any():
            selected.append(i)
    return selected


def paired_return(origin, ends, views, pitch, g):
    """Both endpoint detections must identify the same part of the roof in ground metres."""
    if any(not len(t) for t in ends):
        return None
    candidates = []
    for tip in ends[0]:
        group = [tip]
        for t in ends[1:]:
            near = np.linalg.norm(t - tip, axis=1).argmin()
            if np.linalg.norm(t[near] - tip) <= 0.48:
                group.append(t[near])
        if len(group) != len(views):
            continue
        path = np.stack((origin, np.mean(group, axis=0))) / g
        if not pitch.covers(LineString(path)):
            continue
        profiles = [v.profiles((path[None] - v.origin) * v.scale)[0] for v in views]
        contrast = min(q[2] for q in profiles)
        strength = min(q[6] for q in profiles)
        candidates.append((contrast + 12 * strength, path, float(contrast)))
    return max(candidates, key=lambda a: a[0], default=None)


def step_returns(graph, roof, g, views):
    """Find the end of a transverse crest beside a witnessed step, in both registered photos."""
    checks = [
        c
        for c in graph.get("valleyContactCheck", {}).get("checks", [])
        if c["decision"] == "withheld"
    ]
    if not checks or len(views) < 2:
        return []
    edges = [evidence.observed(view, g)[0] for view in views]
    pitch = roof
    for cover in graph.get("roofAttachments", []):
        pitch = pitch.difference(Polygon(cover["ring"]).buffer(0.025 / g))
    offers = []
    for c in checks:
        side = np.array(c["observedSide"]) * g
        inward = evidence.units(side[1] - side[0])
        tips = []
        for lines in edges:
            d = np.linalg.norm(lines - side[1], axis=2)
            i = np.arange(len(lines))
            near = d.argmin(1)
            end = lines[i, near]
            ray = evidence.units(end - side[1])
            span = lines[:, 1] - lines[:, 0]
            ok = (
                (d.min(1) >= 0.55)
                & (d.min(1) <= 2.8)
                & (d.max(1) > d.min(1) + 0.3)
                & (np.linalg.norm(span, axis=1) > 1.55)
                & (abs(evidence.units(span) @ inward) < 0.60)
                & (ray @ inward > 0.32)
                & (ray @ inward < 0.95)
            )
            tips.append(end[ok])
        best = paired_return(side[1], tips, views, pitch, g)
        if best is None:
            continue
        _, lower, contrast = best
        tip = lower[1] * g
        shoulders = []
        for lines in edges:
            d = np.linalg.norm(lines - tip, axis=2)
            near = d.argmin(1)
            i = np.arange(len(lines))
            end = lines[i, near]
            upstream = evidence.units(lines[i, 1 - near] - end)
            ray = evidence.units(end - tip)
            ok = (
                (d.min(1) >= 0.55)
                & (d.min(1) <= 2.8)
                & (upstream @ inward > 0.85)
                & (ray @ inward > 0.32)
                & (abs(ray @ evidence.units(side[1] - tip)) < 0.92)
            )
            shoulders.append(end[ok])
        upper = paired_return(tip, shoulders, views, pitch, g)
        arms = [("-wing-return", lower, contrast)]
        if upper is not None:
            arms.append(("-opposite-wing-return", upper[1][::-1], upper[2]))
        for suffix, path, contrast in arms:
            offers.append(
                dict(
                    id=c["lineId"] + suffix,
                    points=path.round(6).tolist(),
                    possibleKind="valley",
                    kind="unclassified",
                    reviewOnly=True,
                    reviewReason="Short return between the end of the side seam and the tip of a transverse crest. Check drainage direction.",
                    registeredViews=len(views),
                    contrast=round(float(contrast), 2),
                )
            )
    return offers


def features(graph, views, roof, g):
    old = [q for q in graph.get("lines", []) if q["kind"] == "valley" and len(q["points"]) == 2]
    paths, x = evidence.sample(roof, g, views, graph.get("lines", []), [q["points"] for q in old])
    return paths, x, old


def allowed(graph, roof, g):
    return (
        0.025 <= g <= 0.45
        and roof.is_valid
        and 15 <= roof.area * g * g <= 2500
        and not graph.get("heightSource")
        and not graph.get("terraceModel", {}).get("heightSource")
        and graph.get("source") in (None, "aerial")
        and not graph.get("singlePlaneModel")
        and not graph.get("singlePlaneReview")
        and not graph.get("notchedSurfaceModel")
        and not graph.get("roof_line_edits")
        and not graph.get("geometry_reviewed")
        and not graph.get("terraceSteps")
    )


def cutoff(family, card):
    return card["lowSlopeAdd"] if family == "low-slope" else card["add"]


def anchored(paths, roof, g, old):
    """A known eave outlet and a distinct crossing crest (or two interior crests)."""
    from shapely.affinity import scale

    paths = np.asarray(paths) * g
    if not len(paths):
        return np.zeros(0, bool)
    points, _, reflex, _ = evidence.corners(scale(roof, xfact=g, yfact=g, origin=(0, 0)))
    joins = (
        np.asarray(
            [q["points"] for q in old if q["kind"] in ("ridge", "hip") and len(q["points"]) == 2],
            float,
        ).reshape(-1, 2, 2)
        * g
    )
    if not len(joins):
        return np.zeros(len(paths), bool)
    directions = evidence.units(joins[:, 1] - joins[:, 0])
    lines = evidence.units(paths[:, 1] - paths[:, 0])
    length = np.linalg.norm(joins[:, 1] - joins[:, 0], axis=1)
    ends = paths[:, :, None] - joins[:, 0]
    along = (ends * directions).sum(3)
    dist = np.hypot(
        evidence.cross(ends, directions), np.maximum(0, np.maximum(-along, along - length))
    )
    near = (dist < 0.56) & (abs(lines @ directions.T)[:, None] < 0.93)
    eave = (
        np.linalg.norm(paths[:, :, None] - points[reflex], axis=3).min(2) < 0.56
        if reflex.any()
        else np.zeros(paths.shape[:2], bool)
    )
    crease = near.any(2)
    distinct = crease.all(1) & (np.logical_or(near[:, 0], near[:, 1]).sum(1) >= 2)
    return distinct | (eave[:, 0] & crease[:, 1]) | (eave[:, 1] & crease[:, 0])


def conflicts(path, lines, g):
    line = LineString(path)
    for q in lines:
        other = LineString(q["points"])
        hit = line.intersection(other)
        if hit.is_empty:
            continue
        if hit.geom_type != "Point":
            return True
        # A T can terminate on the side of another crease, but two through-lines cannot cross.
        inside = min(line.project(hit), line.length - line.project(hit)) * g
        inside_other = min(other.project(hit), other.length - other.project(hit)) * g
        if min(inside, inside_other) > 0.25:
            return True
    return False


def insert(graph, path, roof, g, score, family):
    qline = LineString(path)
    if not roof.buffer(0.0005 / g).covers(qline):
        return None
    if any(
        qline.intersects(Polygon(a["ring"]).buffer(0.03 / g))
        for a in graph.get("roofAttachments", [])
    ):
        return None
    old = [np.asarray(q["points"]) * g for q in graph.get("lines", []) if len(q["points"]) == 2]
    if same_branch(path * g, old).any() or conflicts(path, graph["lines"], g):
        return None
    partial = graph.get("faceAudit", {}).get("status") == "needs review"
    if not partial:
        for face in graph.get("roofFaces", []):
            cell = Polygon(face["ring"], face.get("holes", []))
            if not cell.buffer(0.4 / g).covers(qline):
                continue
            ends = [Point(p) for p in path]
            if max(cell.boundary.distance(p) for p in ends) * g > 0.4:
                continue
            snapped = np.array([nearest_points(cell.boundary, p)[0].coords[0] for p in ends])
            if np.linalg.norm(snapped[1] - snapped[0]) * g < 0.55:
                continue
            result = split_channel(graph, dict(owner=face["id"], points=snapped), g, score)
            if result:
                result["lines"][-1]["source"] = "intersecting pitches"
                return result
        # A local photosupported fold on a previously blank roof establishes partial geometry.
        if family != "low-slope" or graph["lines"] or len(graph.get("roofFaces", [])) != 1:
            return None
        graph = {
            **graph,
            "roofFaces": [],
            "layout": "Image-supported folds",
            "faceAudit": {"status": "needs review", "uncertainBoundaries": 0, "openFolds": 0},
        }
    line = dict(
        id="intersecting-pitch-" + key_for(path),
        kind="valley",
        points=path.round(6).tolist(),
        score=round(float(score), 4),
        source="intersecting pitches",
    )
    return {**graph, "lines": [*graph["lines"], line], "status": "partial_trace"}


def apply(
    graph,
    roof,
    g,
    family,
    paths,
    scores,
    old,
    card,
    returns=(),
    anchors=None,
    views=None,
    source_photo=None,
):
    if graph.get("intersectingPitchModel"):
        return graph
    result = graph
    n = len(paths) - len(old)
    omitted = []
    # Retain the local step diagnosis and earlier drawing while refining its adjoining crease.
    stepped_contact = any(
        c["decision"] == "withheld" for c in graph.get("valleyContactCheck", {}).get("checks", [])
    )
    if not stepped_contact:
        for q, score in sorted(zip(old, scores[n:], strict=True), key=lambda pair: pair[1]):
            if (
                score >= card["withdraw"]
                or q.get("inferredUnderCanopy")
                or q.get("source") in ("human", "reviewer")
            ):
                continue
            if len(old) <= 2 and anchored(np.array([q["points"]]), roof, g, graph["lines"])[0]:
                continue
            if q.get("faces") or q.get("faceSpans"):
                candidate = dissolve_duplicate_faces(result, {q["id"]}, roof, g)
                ids = {a["id"] for a in graph.get("roofAttachments", [])}
                if not candidate or any(
                    f not in candidate["roofFaces"] for f in result["roofFaces"] if f["id"] in ids
                ):
                    continue
                result = candidate
            else:
                result = {**result, "lines": [j for j in result["lines"] if j["id"] != q["id"]]}
            omitted.append(q["id"])
    accepted = []
    review = []
    if not stepped_contact:
        if source_photo and views:
            from . import registered_valley_junctions as native

            witnesses = native.for_frame(source_photo, roof, g)
            result, extra, replaced = native.apply(
                result, witnesses, roof, g, paths[:n], scores[:n], card, family, views
            )
            accepted.extend(extra)
            omitted.extend(replaced)
        supported = anchored(paths[:n], roof, g, graph["lines"]) if anchors is None else anchors
        cut = cutoff(family, card)
        floors = np.where(supported, min(cut, card["anchoredAdd"]), cut)
        if family == "low-slope":
            from shapely.affinity import scale

            _, _, reflex, _ = evidence.corners(scale(roof, xfact=g, yfact=g, origin=(0, 0)))
            if not reflex.any():
                floors[:] = 1.01
        rank = np.where(scores[:n] >= floors, scores[:n], -1.0)
        for i in np.argsort(-rank, kind="stable"):
            if rank[i] < 0 or len(accepted) >= 4:
                break
            candidate = insert(result, paths[i], roof, g, scores[i], family)
            if candidate is not None:
                if views is not None and len(views) < 2:
                    if (
                        len(review) < 2
                        and not same_branch(
                            paths[i] * g, [np.array(q["points"]) * g for q in review]
                        ).any()
                    ):
                        review.append(
                            dict(
                                id="review-" + key_for(paths[i]),
                                possibleKind="valley",
                                kind="unclassified",
                                reviewOnly=True,
                                points=paths[i].round(6).tolist(),
                                reviewReason="Confirm the outlet, adjoining crest and pitch of the contributing faces.",
                            )
                        )
                    if len(review) == 2:
                        break
                    continue
                result = candidate
                accepted.append(result["lines"][-1]["id"])
    if returns or review:
        audit = result.get("faceAudit", {})
        result = {
            **result,
            "visibleSeams": [*result.get("visibleSeams", []), *returns, *review],
            "faceAudit": {
                **audit,
                "uncertainBoundaries": audit.get("uncertainBoundaries", 0)
                + len(returns)
                + len(review),
            },
        }
    if result is graph:
        return graph
    from .roof_form_router import envelope_ok

    if not envelope_ok(result, roof, g):
        return graph
    return {
        **result,
        "intersectingPitchModel": dict(
            version=VERSION,
            weightsSha256=card["weightsSha256"],
            added=accepted,
            withdrawn=omitted,
            shortReturnsForReview=[r["id"] for r in returns],
            proposedForReview=[r["id"] for r in review],
        ),
    }


def revise(graph, family, views, roof, g, source_photo=None):
    if not views or not allowed(graph, roof, g) or graph.get("intersectingPitchModel"):
        return graph
    card, head = registered()
    paths, x, old = features(graph, views, roof, g)
    scores = estimates(x, head).ravel() if len(x) else np.empty(0)
    return apply(
        graph,
        roof,
        g,
        family,
        paths,
        scores,
        old,
        card,
        step_returns(graph, roof, g, views),
        views=views,
        source_photo=source_photo,
    )
