"""Fit complete roof channels between eaves and face junctions, including gabled projections."""

import hashlib

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import split

from . import measured_valley_branches as laser
from . import roof_fold_evidence as evidence
from . import roof_segment_model as segments
from .valley_return_detector import corners


def unit(p):
    return p / max(np.linalg.norm(p), 1e-8)


def coordinates(line):
    return np.asarray(line.coords)[[0, -1]]


def profile_segments(obs):
    profile = obs.profile
    grey = np.clip(profile.photo * 255, 0, 255).astype("uint8")
    raw = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(grey)[0]
    photo = [] if raw is None else raw.reshape(-1, 2, 2) + profile.origin
    if len(photo):
        sizes = np.linalg.norm(photo[:, 1] - photo[:, 0], axis=1) * obs.g
        photo = photo[np.argsort(-sizes, kind="stable")[:60]]
    heights = []
    if profile.height is not None:
        # Intersections proposes several endpoints per measured line. The face determines the endpoints here.
        directions = set()
        for line, _ in laser.intersections(profile.height, profile.mask, profile.cell):
            path = profile.ref + line * profile.cell / obs.g
            u = unit(path[1] - path[0])
            normal = u[::-1] * [-1, 1]
            key = tuple(np.rint([*(u * 50), np.dot(normal, line[0]) * profile.cell * 8]))
            if key not in directions:
                directions.add(key)
                heights.append(path)
    return np.asarray(photo).reshape(-1, 2, 2), heights


def proposals(obs, graph):
    roof, g = obs.roof, obs.g
    faces = {f["id"]: Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]}
    recess = list(corners(roof, g))
    photo, heights = profile_segments(obs)
    rows = []
    for q in graph["lines"]:
        if q["kind"] in evidence.KINDS:
            rows.append(
                dict(kind="existing", role=q["kind"], uid=q["id"], points=q["points"], support=1.0)
            )
    for path, i, j, drawn in evidence.spans(graph, g):
        if drawn is None:
            names = [graph["roofFaces"][k]["id"] for k in (i, j)]
            rows.append(
                dict(kind="border", role="", faces=names, points=path.tolist(), support=1.0)
            )
    extent = np.linalg.norm(np.subtract(roof.bounds[2:], roof.bounds[:2])) + 1 / g
    nodes = [p for q in graph["lines"] for p in q["points"]]
    candidates = {}
    eaves = np.array([p for p, *_ in recess]).reshape(-1, 2)

    def offer(owner, face, seed, origin, attach=None):
        d = seed[1] - seed[0]
        size = np.linalg.norm(d)
        if size * g < 0.60:
            return
        u = d / size
        ray = LineString((seed[0] - u * extent, seed[1] + u * extent))
        centre = Point(seed.mean(0))
        for edge in segments.pieces(face.intersection(ray)):
            length = edge.length * g
            if not 0.95 <= length <= 27 or edge.distance(centre) * g > (
                1.5 if attach is not None else 0.35
            ):
                continue
            path = coordinates(edge)
            if attach is not None and np.linalg.norm(path - attach, axis=1).min() * g > 0.20:
                continue
            # A chord along an eave cannot split a face.
            if face.boundary.distance(edge.interpolate(0.5, normalized=True)) * g < 0.26:
                continue
            observed = (
                LineString(seed).intersection(edge.buffer(0.07 / g, cap_style="flat")).length * g
            )
            share = min(1, observed / length)
            if origin in ("photo", "height") and (share < 0.25 or observed < 0.93):
                continue
            if origin == "photo" and len(eaves):
                near = np.linalg.norm(path[:, None] - eaves, axis=2).min() * g
                if near > 1.75 and share < 0.51:
                    continue
            key = (owner, *sorted(tuple(x) for x in np.rint(path * g * 10).astype(int)))
            item = candidates.setdefault(
                key,
                dict(
                    kind="cut", role="", owner=owner, points=path.tolist(), support=0.0, sources=[]
                ),
            )
            if origin not in item["sources"]:
                item["sources"].append(origin)
            if share > item["support"]:
                item["points"], item["support"] = path.tolist(), share

    for owner, face in faces.items():
        if face.area * g * g < 2.2:
            continue
        for p, direction, _ in recess:
            if face.boundary.distance(Point(p)) * g > 0.16:
                continue
            for angle in (0, -12, 12, -24, 24):
                rad = np.deg2rad(angle)
                axis = direction * np.cos(rad) + direction[::-1] * [-1, 1] * np.sin(rad)
                offer(owner, face, np.array((p, p + axis * 3 / g)), "corner", p)
            for n in nodes:
                delta = np.asarray(n) - p
                if 1.0 < np.linalg.norm(delta) * g < 17 and unit(delta) @ direction > 0.69:
                    offer(owner, face, np.array((p, n)), "joint", p)
        for origin, seeds in (("height", heights), ("photo", photo)):
            for path in seeds:
                if face.distance(Point(path.mean(0))) * g < 0.32:
                    offer(owner, face, path, origin)
    ranked = sorted(
        candidates.values(),
        key=lambda q: (("height" in q["sources"] or "joint" in q["sources"]), q["support"]),
        reverse=True,
    )
    return rows + ranked[:160], recess


def key_for(points):
    return hashlib.sha256(np.round(points, 4).astype("<f8").tobytes()).hexdigest()[:12]


def split_channel(graph, q, g, score):
    path = np.array(q["points"])
    tag = key_for(path)
    axis = unit(path[1] - path[0])
    cutter = LineString(path + np.array([-axis, axis]) * 0.003 / g)
    native = LineString(path)
    for f in graph["roofFaces"]:
        # Only the original parent or one of its children can hold this channel.
        if not (f["id"] == q["owner"] or f["id"].startswith(q["owner"] + "/")):
            continue
        shape = Polygon(f["ring"], f["holes"])
        if not shape.buffer(0.002 / g).covers(native):
            continue
        children = sorted(segments.polygons(split(shape, cutter)), key=lambda v: -v.area)
        if len(children) != 2 or children[1].area * g**2 < 0.48:
            continue
        borders = [p.boundary.buffer(0.025 / g) for p in children]
        if not all(b.covers(native) for b in borders):
            continue
        parent = f["id"]
        names = (parent, parent + "/" + tag)

        def reassign(row, parent=parent, names=names, borders=borders):
            if parent not in row.get("faces", []):
                return [row]
            line = LineString(row["points"])
            stops = [line.project(Point(x)) for x in path if line.distance(Point(x)) * g < 0.026]
            stops = [
                0,
                *sorted(set(v for v in stops if min(v, line.length - v) * g > 0.014)),
                line.length,
            ]
            parts = []
            for a, b in zip(stops[:-1], stops[1:], strict=True):
                piece = LineString((line.interpolate(a), line.interpolate(b)))
                who = next((i for i, border in enumerate(borders) if border.covers(piece)), None)
                if who is None:
                    return []
                parts.append(
                    {
                        **row,
                        "points": coordinates(piece).round(6).tolist(),
                        "faces": [names[who] if k == parent else k for k in row["faces"]],
                    }
                )
            return parts

        remapped = []
        for row in graph["lines"]:
            spans = [reassign(span) for span in row.get("faceSpans", [row])]
            if any(not parts for parts in spans):
                break
            parts = [part for group in spans for part in group]
            if len(parts) == 1:
                remapped.append({**row, "faces": parts[0].get("faces", [])})
            else:
                # A physical ridge continues through a T. Only its adjoining face changes there.
                physical = {k: v for k, v in row.items() if k != "faces"}
                physical["faceSpans"] = [
                    dict(
                        id=f"{row['id']}-span-{i + 1}", points=piece["points"], faces=piece["faces"]
                    )
                    for i, piece in enumerate(parts)
                ]
                remapped.append(physical)
        else:
            hidden = []
            for row in graph.get("visibleSeams", []):
                for i, part in enumerate(reassign(row)):
                    hidden.append({**part, "id": row["id"] if i == 0 else f"{row['id']}-{tag}-{i}"})
            faces = [v for v in graph["roofFaces"] if v["id"] != parent]
            faces.extend(
                {**segments.face_data(p, i, g), "id": names[i]} for i, p in enumerate(children)
            )
            remapped.append(
                dict(
                    id="wing-channel-" + tag,
                    kind="valley",
                    points=path.round(6).tolist(),
                    faces=list(names),
                    score=round(float(score), 4),
                    source="wing channel",
                )
            )
            return {**graph, "lines": remapped, "visibleSeams": hidden, "roofFaces": faces}
    return None
