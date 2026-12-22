"""Fit a short wing ridge and its adjoining folds to the same photographed junctions."""

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from .intersecting_pitch_evidence import cross, units
from .intersecting_pitch_valleys import allowed
from .roof_form_router import envelope_ok

VERSION = "photographed-wing-crest-v1"


def supporting_runs(path, observed, max_offset, minimum_overlap):
    """Indices of finite observed segments following the proposed arm, in ground metres."""
    direction = units(path[1] - path[0])
    length = np.linalg.norm(path[1] - path[0])
    along = (observed - path[0]) @ direction
    share = np.minimum(along.max(1), length) - np.maximum(along.min(1), 0)
    offset = abs(cross(observed - path[0], direction)).mean(1)
    axes = units(observed[:, 1] - observed[:, 0])
    return observed[
        (abs(axes @ direction) >= np.cos(np.deg2rad(23)))
        & (offset < max_offset)
        & (share >= minimum_overlap)
    ]


def crossing(crest, run):
    axis = units(crest[1] - crest[0])
    other = units(run[1] - run[0])
    det = cross(axis, other)
    if abs(det) < 0.42:
        return None
    return crest[0] + axis * cross(run[0] - crest[0], other) / det


def fit_view(crest, arms, eaves, observed):
    """The optical crest must end at two different, finite transverse observations."""
    length = np.linalg.norm(crest[1] - crest[0])
    options = []
    for span in supporting_runs(crest, observed, 0.70, 0.60 * length):
        if np.linalg.norm(span[0] - crest[0]) > np.linalg.norm(span[1] - crest[0]):
            span = span[::-1]
        if np.max(np.linalg.norm(span - crest, axis=1)) > min(1.1, 0.5 * length):
            continue
        if np.max(abs(eaves @ units(span[1] - span[0]))) < 0.97:
            continue
        tips = []
        for i, incident in enumerate(arms):
            votes = []
            for arm in incident:
                reach = np.linalg.norm(arm[1] - arm[0])
                for run in supporting_runs(arm, observed, 0.65, min(1.25, 0.55 * reach)):
                    xy = crossing(span, run)
                    if xy is None:
                        continue
                    if (
                        np.linalg.norm(xy - span[i]) <= min(0.55, 0.24 * length)
                        and np.linalg.norm(run - xy, axis=1).min() <= 0.70
                        and np.max((run - xy) @ units(arm[1] - arm[0])) >= 0.70
                    ):
                        votes.append(xy)
            if not votes or np.linalg.norm(np.ptp(votes, axis=0)) > 0.32:
                break
            tips.append(np.median(votes, axis=0))
        if len(tips) == 2 and np.linalg.norm(tips[1] - tips[0]) >= 0.70 * length:
            if np.max(np.linalg.norm(np.asarray(tips) - crest, axis=1)) <= min(1.0, 0.45 * length):
                options.append(tips)
    if not options or np.linalg.norm(np.ptp(options, axis=0), axis=1).max() > 0.32:
        return None
    return np.median(options, axis=0)


def valley_contact(path, fitted, near, observations, g):
    """Distinguish a shared fork from a genuine T using the approach from the inner eave."""
    end = fitted[near]
    target = np.array([end, path[1]])
    length = np.linalg.norm(target[1] - end)
    resolution = np.clip(2.5 * g, 0.18, 0.34)
    hits = []
    for observed in observations:
        for run in supporting_runs(target, observed, resolution, min(1.9, 0.45 * length)):
            xy = crossing(fitted, run)
            if xy is None or np.linalg.norm(xy - end) > 0.80:
                continue
            along = (run - xy) @ units(path[1] - end)
            if along.min() < -0.20 or along.min() > min(1.9, 0.39 * length):
                continue
            hits.append(xy)
    if hits and max(np.linalg.norm(xy - end) for xy in hits) <= resolution:
        return end
    # A resolved intersection farther down the crest retains its own junction.
    if hits and np.linalg.norm(np.ptp(hits, axis=0)) <= resolution:
        xy = np.median(hits, axis=0)
        if (
            0
            < (xy - fitted[0]) @ units(fitted[1] - fitted[0])
            < np.linalg.norm(fitted[1] - fitted[0])
        ):
            return xy
    return None


def proposed_nodes(crest, paths, valley_indices, corners, observations, g):
    length = np.linalg.norm(crest[1] - crest[0])
    if not 1.05 <= length <= 5.0:
        return None
    direction = units(crest[1] - crest[0])
    contacts = []
    for idx in valley_indices:
        for path in (paths[idx], paths[idx][::-1]):
            along = (path[0] - crest[0]) @ direction
            if (
                not -0.015 <= along <= length + 0.015
                or abs(cross(path[0] - crest[0], direction)) > 0.03
            ):
                continue
            distance = np.linalg.norm(corners[:, 1] - path[1], axis=1)
            which = distance.argmin()
            if distance[which] <= 0.32 and min(along, length - along) <= min(0.70, 0.28 * length):
                contacts.append((path, along, which))
    if not contacts:
        return None
    arms = []
    for tip in crest:
        distances = np.linalg.norm(paths - tip, axis=2)
        adjacent = np.flatnonzero((distances.min(1) < 0.003) & (distances.max(1) > 0.9))
        arms.append(
            [
                paths[i] if distances[i, 0] < distances[i, 1] else paths[i, ::-1]
                for i in adjacent
                if abs(units(paths[i, 1] - paths[i, 0]) @ direction) < 0.95
            ]
        )
    if not all(arms):
        return None
    eaves = np.vstack([units(corners[j, [0, 2]] - corners[j, 1]) for _, _, j in contacts])
    fits = [fit for obs in observations if (fit := fit_view(crest, arms, eaves, obs)) is not None]
    if not fits or np.linalg.norm(np.ptp(fits, axis=0), axis=1).max() > max(0.27, 2 * g):
        return None
    fitted = np.median(fits, axis=0)
    if np.linalg.norm(crest - fitted, axis=1).max() < max(0.18, 1.4 * g):
        return None
    moves = [(crest[0], fitted[0]), (crest[1], fitted[1])]
    for path, along, _ in contacts:
        if min(along, length - along) < 0.003:
            continue
        target = valley_contact(path, fitted, int(along > length / 2), observations, g)
        if target is not None:
            moves.append((path[0], target))
    return moves


def move_graph(graph, roof, g, crest, moves):
    """Transform all representations of a junction, including interior T contacts and face rings."""
    old, new = np.moveaxis(np.asarray(moves), 1, 0)
    axis = units(crest[1] - crest[0])
    length = np.linalg.norm(crest[1] - crest[0])

    def point(xy):
        p = np.asarray(xy) * g
        diff = np.linalg.norm(old - p, axis=1)
        if diff.min() <= 0.003:
            q = new[diff.argmin()]
        else:
            along = (p - crest[0]) @ axis
            if not 0 < along < length or abs(cross(p - crest[0], axis)) > 0.003:
                return xy
            q = new[0] + (new[1] - new[0]) * (along / length)
        return (q / g).round(6).tolist()

    def line(row):
        adjusted = {**row, "points": [point(p) for p in row["points"]]}
        if "lengthM" in row and adjusted["points"] != row["points"]:
            adjusted["lengthM"] = round(LineString(adjusted["points"]).length * g, 3)
        if "faceSpans" in row:
            adjusted["faceSpans"] = [line(s) for s in row["faceSpans"]]
        return adjusted

    result = {**graph}
    for key in ("lines", "visibleSeams"):
        if key in graph:
            result[key] = [line(q) for q in graph[key]]
    result["apexes"] = [{**q, "point": point(q["point"])} for q in graph.get("apexes", [])]
    if "wingJunctionRouting" in graph:
        route = graph["wingJunctionRouting"]
        result["wingJunctionRouting"] = {
            **route,
            "junctions": [{**q, "point": point(q["point"])} for q in route["junctions"]],
        }
    faces = []
    for f in graph.get("roofFaces", []):
        ring = [point(p) for p in f["ring"]]
        holes = [[point(p) for p in h] for h in f.get("holes", [])]
        if ring == f["ring"] and holes == f.get("holes", []):
            faces.append(f)
            continue
        poly = Polygon(ring, holes)
        if not poly.is_valid or poly.area <= 0:
            return None
        faces.append({**f, "ring": ring, "holes": holes, "areaM2": round(poly.area * g**2, 3)})
    result["roofFaces"] = faces
    if not envelope_ok(result, roof, g):
        return None
    before = [LineString(q["points"]) for q in graph["lines"]]
    after = [LineString(q["points"]) for q in result["lines"]]
    for i, path in enumerate(after):
        if path.equals(before[i]):
            continue
        if path.length * g < 0.03:
            return None
        for j, other in enumerate(after):
            if j == i or not path.intersects(other):
                continue
            hit = path.intersection(other)
            if (
                hit.geom_type == "Point"
                and min(path.boundary.distance(hit), other.boundary.distance(hit)) * g < 0.003
            ):
                continue
            if before[i].relate(before[j]) != path.relate(other):
                return None
    return result


def revise(graph, roof, g, views):
    if (
        not allowed(graph, roof, g)
        or graph.get("roofForm", {}).get("family") == "low-slope"
        or graph.get("roofAttachments")
        or graph.get("crestContacts")
        or not views
    ):
        return graph
    lines = graph.get("lines", [])
    if any(
        q.get("source") in ("human", "reviewer")
        or q.get("heightSource")
        or q.get("reviewOnly")
        or q.get("inferredUnderCanopy")
        for q in lines
    ):
        return graph
    roles = [
        i
        for i, q in enumerate(lines)
        if q["kind"] in ("hip", "valley", "ridge") and len(q["points"]) == 2
    ]
    valleys = [i for i, k in enumerate(roles) if lines[k]["kind"] == "valley"]
    if not valleys or not any(lines[i]["kind"] == "ridge" for i in roles):
        return graph
    marks = graph.get("eaveKeypoints", {})
    if marks.get("applied"):
        roof = Polygon(marks["ring"], marks.get("holes", []))
    ring = np.asarray(roof.exterior.coords[:-1]) * g
    axes = units(np.roll(ring, -1, axis=0) - ring)
    inner = cross(np.roll(axes, 1, axis=0), axes) * (1 if roof.exterior.is_ccw else -1) < -0.55
    corners = np.stack((np.roll(ring, 1, axis=0), ring, np.roll(ring, -1, axis=0)), axis=1)[inner]
    if not len(corners):
        return graph
    observations = [(v.segments / v.scale + v.origin) * g for v in views if len(v.segments) >= 3]
    if not observations:
        return graph
    result, changes, fitted_indices = graph, [], []
    for index in roles:
        if lines[index]["kind"] != "ridge":
            continue
        crest = np.asarray(result["lines"][index]["points"]) * g
        if any(roof.boundary.distance(Point(p / g)) * g < 0.5 for p in crest):
            continue
        paths = np.asarray([result["lines"][i]["points"] for i in roles]) * g
        moves = proposed_nodes(crest, paths, valleys, corners, observations, g)
        if not moves:
            continue
        revised = move_graph(result, roof, g, crest, moves)
        if revised is not None and all(
            revised["lines"][i]["points"] == result["lines"][i]["points"] for i in fitted_indices
        ):
            changes.append(
                dict(
                    ridge=lines[index]["id"],
                    before=(crest / g).round(6).tolist(),
                    after=revised["lines"][index]["points"],
                    attachedValleys=[
                        result["lines"][i]["id"]
                        for i in roles
                        if lines[i]["kind"] == "valley"
                        and result["lines"][i]["points"] != revised["lines"][i]["points"]
                    ],
                )
            )
            result = revised
            fitted_indices.append(index)
    return (
        {**result, "crestContacts": {"version": VERSION, "ridges": changes}} if changes else graph
    )
