"""Draw one physical valley per straight run while retaining its face-by-face incidence."""

import json
from functools import lru_cache

import numpy as np
from shapely.geometry import LineString, Point

from . import roof_gable_length as previous
from . import roof_valley_gable_fit as eaves
from . import roof_valley_mesh as mesh
from .roof_gable_profiles import RoofProfile

VERSION = "continuous-valleys-v44"
CARD = previous.CARD.with_name(VERSION + ".json")
DIGEST = previous.DIGEST
parent = previous.parent


def identity():
    return dict(
        engine=DIGEST(__file__),
        mesh=DIGEST(mesh.__file__),
        outlets=DIGEST(eaves.__file__),
        previous=DIGEST(previous.CARD),
    )


@lru_cache(maxsize=1)
def _check(raw, hashes):
    record = json.loads(raw)
    if record["sha256"] != dict(hashes) or record["version"] != VERSION:
        raise ValueError("Continuous valley geometry has changed since registration")
    return record


def registered():
    previous.registered()
    return _check(CARD.read_bytes(), tuple(identity().items()))


def chains(graph, roof, g):
    """Walk unambiguous degree-two valley vertices, retaining real junctions and bends."""
    rows = [q for q in graph["lines"] if q["kind"] == "valley"]
    if len(rows) < 2:
        return [[(q["id"], 0)] for q in rows]
    coords = np.asarray([q["points"] for q in rows])
    touch = 0.012 / g
    stop = max(0.10, 0.65 * g) / g
    margin = min(0.15, 0.70 * g) / g
    other = [LineString(q["points"]) for q in graph["lines"] if q["kind"] != "valley"]
    peaks = [Point(a["point"]) for a in graph["apexes"]]
    neighbours = {}
    paths = [LineString(p) for p in coords]
    for i, pair in enumerate(coords):
        for end, middle in enumerate(pair):
            hits = np.argwhere(np.linalg.norm(coords - middle, axis=2) <= touch)
            if len(hits) != 2:
                continue
            j, side = next(((int(k), int(s)) for k, s in hits if k != i), (-1, -1))
            if j < 0 or not set(rows[i].get("faces", [])) & set(rows[j].get("faces", [])):
                continue
            vertex = Point(middle)
            if (
                roof.boundary.distance(vertex) <= stop
                or any(p.distance(vertex) <= stop for p in other + peaks)
                or any(p.distance(vertex) <= stop for k, p in enumerate(paths) if k not in (i, j))
            ):
                continue
            a, b = pair[1 - end] - middle, coords[j, 1 - side] - middle
            if a @ b > -np.cos(np.deg2rad(8)) * np.linalg.norm(a) * np.linalg.norm(b):
                continue
            neighbours[i, end] = (j, side)

    seen, groups = set(), []
    # Sorting the terminals gives the same endpoints and names for any incoming edge order.
    terminals = sorted(
        (tuple(p), rows[i]["id"], i, end)
        for i, pair in enumerate(coords)
        for end, p in enumerate(pair)
        if (i, end) not in neighbours
    )
    for _, _, i, start in terminals:
        if i in seen:
            continue
        seq = []
        while i not in seen:
            seen.add(i)
            seq.append((i, start))
            if (i, 1 - start) not in neighbours:
                break
            i, start = neighbours[i, 1 - start]
        vertices = np.array([coords[k, s] for k, s in seq] + [coords[seq[-1][0], 1 - seq[-1][1]]])
        chord = vertices[-1] - vertices[0]
        length = np.linalg.norm(chord)
        if length > touch:
            along = (vertices - vertices[0]) @ (chord / length)
            error = np.linalg.norm(vertices - vertices[0] - along[:, None] * chord / length, axis=1)
        if (
            len(seq) > 1
            and length > touch
            and error.max() <= margin
            and (np.diff(along) > touch).all()
            and roof.buffer(0.001 / g).covers(LineString(vertices[[0, -1]]))
        ):
            groups.append([(rows[k]["id"], s) for k, s in seq])
        else:
            groups.extend([[(rows[k]["id"], 0)] for k, _ in seq])
    groups.extend([[(q["id"], 0)] for i, q in enumerate(rows) if i not in seen])
    return groups


def run_points(group, lines):
    a, b = group[0], group[-1]
    return np.array([lines[a[0]]["points"][a[1]], lines[b[0]]["points"][1 - b[1]]])


def eave_changes(groups, lines, roof, g, profile, peaks):
    changes = {}
    ends = np.array([run_points(gr, lines) for gr in groups])
    tol = 0.012 / g
    for ridge in (q for q in lines.values() if q["kind"] == "ridge"):
        for root, away in (ridge["points"], ridge["points"][::-1]):
            root = np.asarray(root)
            paired = np.argwhere(np.linalg.norm(ends - root, axis=2) <= tol)
            if len(paired) != 2 or paired[0, 0] == paired[1, 0]:
                continue
            if any(
                LineString(q["points"]).distance(Point(root)) <= tol
                for q in lines.values()
                if q["kind"] != "valley" and q["id"] != ridge["id"]
            ):
                continue
            tips = [ends[i, 1 - side] for i, side in paired]
            rays = np.asarray(tips) - root
            rays /= np.linalg.norm(rays, axis=1)[:, None]
            crest = np.array(away) - root
            crest /= np.linalg.norm(crest)
            bisector = rays.sum(axis=0)
            if abs(rays[0] @ rays[1]) > 0.65 or bisector @ crest < 0.96 * np.linalg.norm(bisector):
                continue
            for j, proposed in eaves.outlets(profile, roof, root, tips, np.asarray(away)).items():
                i, side = paired[j]
                old_tip = Point(tips[j])
                member_ids = {uid for uid, _ in groups[i]}
                if (
                    roof.boundary.distance(old_tip) <= tol
                    or any(Point(p["point"]).distance(old_tip) <= tol for p in peaks)
                    or any(
                        LineString(q["points"]).distance(old_tip) <= tol
                        for uid, q in lines.items()
                        if uid not in member_ids
                    )
                ):
                    continue
                changes[i] = (1 - side, proposed)
    return changes


def face_edges(graph):
    """Expose the finer mesh incidence to consumers that operate on individual face pairs."""
    return [edge for q in graph["lines"] for edge in q.get("faceSpans", [q])]


def revise(im, roof, g, graph, surface=None):
    registered()
    if graph.get("version") == VERSION:
        return graph
    lines = {q["id"]: q for q in graph["lines"]}
    groups = chains(graph, roof, g)
    fixes = {}
    if (
        surface is not None
        and len(groups) >= 2
        and any(q["kind"] == "ridge" for q in lines.values())
    ):
        fixes = eave_changes(
            groups, lines, roof, g, RoofProfile(im, roof, g, surface), graph["apexes"]
        )
    physical, replacements, trimmed = {}, {}, []
    for i, group in enumerate(groups):
        if len(group) == 1 and i not in fixes:
            continue
        ends = run_points(group, lines)
        original = np.array(
            [lines[uid]["points"][:: 1 if side == 0 else -1] for uid, side in group]
        )
        direction = ends[1] - ends[0]
        length_sq = direction @ direction
        if length_sq <= 0:
            continue
        fractions = np.r_[0, np.clip((original[:-1, 1] - ends[0]) @ direction / length_sq, 0, 1), 1]
        for shorten in [True, False] if i in fixes else [False]:
            if not shorten and len(group) == 1:
                continue
            target = ends.copy()
            if shorten:
                side, point = fixes[i]
                target[side] = point
            corners = target[0] + fractions[:, None] * (target[1] - target[0])
            new = np.stack((corners[:-1], corners[1:]), axis=1)
            if not roof.buffer(0.001 / g).covers(LineString(target)):
                continue
            moved = mesh.align(graph, roof, g, list(zip(original, new, strict=True)))
            if moved is None:
                continue
            graph = moved
            lines = {q["id"]: q for q in graph["lines"]}
            if shorten:
                trimmed.append(
                    dict(
                        line=group[0][0],
                        changeM=round(
                            float(
                                (
                                    np.linalg.norm(ends[1] - ends[0])
                                    - np.linalg.norm(target[1] - target[0])
                                )
                                * g
                            ),
                            3,
                        ),
                    )
                )
            if len(group) == 1:
                break
            ids = [uid for uid, _ in group]
            run_id = "valley-run-" + "+".join(ids)
            spans = [
                {**lines[uid], "points": lines[uid]["points"][:: 1 if side == 0 else -1]}
                for uid, side in group
            ]
            physical[run_id] = dict(
                id=run_id,
                kind="valley",
                points=target.round(6).tolist(),
                faceSpans=spans,
                source=VERSION,
            )
            if all(set(s["faces"]) == set(spans[0]["faces"]) for s in spans):
                physical[run_id]["faces"] = spans[0]["faces"]
            replacements.update(dict.fromkeys(ids, run_id))
            break
    drawn, used = [], set()
    for q in graph["lines"]:
        uid = replacements.get(q["id"], q["id"])
        if uid not in used:
            drawn.append(physical.get(uid, q))
            used.add(uid)
    forks = [
        {**f, "arms": [replacements.get(uid, uid) for uid in f["arms"]]}
        for f in graph.get("gableJunctions", [])
    ]
    return {
        **graph,
        "lines": drawn,
        "gableJunctions": forks,
        "version": VERSION,
        "checkpointSha256": DIGEST(CARD),
        "status": "continuous straight valleys",
        "valleyContinuity": {"joinedRuns": len(physical), "outletChanges": trimmed},
    }


def complete(im, roof, g, field, previous_graph, base, surface=None):
    return revise(
        im, roof, g, previous.complete(im, roof, g, field, previous_graph, base, surface), surface
    )


def predict(im, roof, g, surface=None):
    return revise(im, roof, g, previous.predict(im, roof, g, surface), surface)
