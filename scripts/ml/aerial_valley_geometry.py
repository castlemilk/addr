"""Build runoff paths from inside eave corners and image junctions, independent of the old faces."""

import heapq

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, split, unary_union

from .roof_gable_channels import face_path, wings
from .roof_segment_model import face_data, polygons
from .roof_structure import _skeleton_for_outline
from .roof_wing_channel_geometry import key_for, unit
from .roof_wing_channel_geometry import proposals as face_proposals
from .valley_return_detector import corners

SOURCES = (
    "skeleton",
    "wing",
    "ridge-end",
    "photo",
    "photo-pair",
    "existing",
    "face",
    "endpoint",
    "mapped seam",
    "opposing slopes",
    "plane boundary",
    "ridge reassessment",
    "hip reassessment",
)


def skeleton_paths(roof, g):
    shape = orient(roof.simplify(0.16 / g, preserve_topology=True), sign=1)
    ring = np.array(shape.exterior.coords[:-1])
    if not shape.is_valid or len(ring) > 128 or len(ring) < 4:
        return
    # The solver's tolerance is expressed in its input coordinates. Centre this roof in metres.
    from shapely import affinity

    centre = ring[0]
    scaled = affinity.scale(affinity.translate(shape, *-centre), g, g, origin=(0, 0))
    try:
        tree = _skeleton_for_outline(scaled, list(scaled.exterior.coords[:-1]))
        arcs = list(tree.arc_iterator())
    except (ArithmeticError, IndexError, KeyError, RuntimeError, ValueError):
        return
    nodes, neighbors = {}, {}
    for a, b in arcs:
        for n in (a, b):
            nodes[n._skn_id] = (np.array([n.position.x, n.position.y]) / g + centre, n.time)
        u, v = a._skn_id, b._skn_id
        dist = np.linalg.norm(nodes[u][0] - nodes[v][0]) * g
        neighbors.setdefault(u, []).append((v, dist))
        neighbors.setdefault(v, []).append((u, dist))
    inward = [p for p, _, _ in corners(roof, g)]
    if not inward:
        return
    for a, (start, time) in nodes.items():
        if time > 1e-7 or min(np.linalg.norm(p - start) for p in inward) * g > 0.07:
            continue
        for tip, _ in neighbors[a]:
            end, t = nodes[tip]
            if t <= 1e-7 or np.linalg.norm(end - start) * g < 0.6:
                continue
            # A second path through the same junction supplies a connected local subdivision.
            todo, used = [(0.0, tip, [])], {a}
            while todo:
                d, n, route = heapq.heappop(todo)
                if n in used:
                    continue
                used.add(n)
                if nodes[n][1] <= 1e-7:
                    yield start, end, [nodes[i][0] for i in route]
                    break
                for k, cost in neighbors[n]:
                    if k not in used:
                        heapq.heappush(todo, (d + cost, k, [*route, k]))


def proposals(obs, graph, axes=None, slopes=None):
    roof, g = obs.roof, obs.g
    recess = list(corners(roof, g))
    edges = [(q["id"], np.asarray(q["points"], float)) for q in graph["lines"]]
    faces = [Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]]
    if not faces:
        return [], recess
    boundaries = unary_union([p.boundary for p in faces])
    inside = roof.buffer(0.012 / g)
    result = {}

    def offer(a, b, source, tail=(), uid=None, head=(), change=None):
        path = np.array([a, b], float)
        length = np.linalg.norm(path[1] - path[0]) * g
        if not 0.55 < length < 35 or (uid is None and not inside.covers(LineString(path))):
            return
        key = (
            ("line", uid or change)
            if uid or change
            else tuple(sorted(tuple(p) for p in np.round(path * g / 0.13)))
        )
        if key not in result:
            result[key] = dict(
                points=path.tolist(),
                sources=[],
                tail=[np.asarray(p).tolist() for p in tail],
                head=[np.asarray(p).tolist() for p in head],
                uid=uid,
                change=change,
            )
        if source not in result[key]["sources"]:
            result[key]["sources"].append(source)

    for q in graph["lines"]:
        if q["kind"] == "valley":
            offer(*q["points"], "existing", uid=q["id"])
        elif slopes is not None and q["kind"] in ("ridge", "hip"):
            offer(*q["points"], q["kind"] + " reassessment", change=q["id"])

    scaffolds = list(skeleton_paths(roof, g)) if recess else []
    for a, b, tail in scaffolds:
        offer(a, b, "skeleton", tail)
    for a, d, _t, n, _front, width in wings(roof, g):
        mid = (a + d) / 2
        for depth in (0.32, 0.50, 0.72):
            j = mid - n * depth * width / g
            if roof.contains(Point(j)):
                offer(a, j, "wing", [d])
                offer(d, j, "wing", [a])

    gray = np.clip(obs.profile.photo * 255, 0, 255).astype("u1")
    detected = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    photo = (
        np.empty((0, 2, 2)) if detected is None else detected.reshape(-1, 2, 2) + obs.profile.origin
    )
    lengths = np.linalg.norm(photo[:, 1] - photo[:, 0], axis=1) * g
    photo = photo[np.argsort(-lengths, kind="stable")[:70]]
    photo = [
        p
        for p in photo
        if np.linalg.norm(p[1] - p[0]) * g > 1.05 and roof.contains(Point(p.mean(0)))
    ]
    anchors = [(p, direction) for p, direction, _ in recess]
    joints = [p for _, seg in edges for p in seg if roof.boundary.distance(Point(p)) * g > 0.42]

    def snapped(p, tolerance):
        q = Point(p)
        if boundaries.distance(q) * g > tolerance:
            return None
        return np.array(nearest_points(q, boundaries)[1].coords[0])

    # Native seams can meet where the earlier roof partition has no vertex.
    rooted = []
    for seg in photo:
        for a, b in (seg, seg[::-1]):
            start = snapped(a, 0.48)
            if start is None or np.linalg.norm(b - start) * g < 1.05:
                continue
            rooted.append((start, b))
            end = snapped(b, 0.48)
            if end is not None and np.linalg.norm(end - start) * g >= 1.1:
                offer(start, end, "photo")
    for a, direction in anchors:
        for b in sorted(joints, key=lambda p: np.linalg.norm(p - a))[:16]:
            v = b - a
            if 1.0 < np.linalg.norm(v) * g < 18 and unit(v) @ direction > 0.79:
                offer(a, b, "ridge-end")
        for start, tip in rooted:
            if np.linalg.norm(start - a) * g > 1.15 or unit(tip - a) @ direction < 0.62:
                continue
            end = snapped(tip, 0.72)
            if end is not None:
                offer(a, end, "photo")
            for c, b, tail in scaffolds:
                if np.linalg.norm(a - c) * g < 0.15 and np.linalg.norm(tip - b) * g < 1.25:
                    offer(a, tip, "photo", tail)
    # Two distinctly oriented image seams meeting at an interior node and reaching existing boundaries.
    for i, (a, b) in enumerate(rooted):
        for c, d in rooted[i + 1 :]:
            offset = np.linalg.norm(b - d) * g
            if offset > 0.68 or np.linalg.norm(a - c) * g < 1.4:
                continue
            j = (b + d) / 2
            if abs(unit(a - j) @ unit(c - j)) > 0.84 or boundaries.distance(Point(j)) * g < 0.35:
                continue
            if inside.covers(LineString((j, c))) and inside.covers(LineString((j, a))):
                offer(a, j, "photo-pair", [c])
                offer(c, j, "photo-pair", [a])
    if axes is not None:
        old, _ = face_proposals(obs, graph)
        for opt in old:
            if opt["kind"] != "existing":
                offer(*opt["points"], "face")
        # A predicted centre can be far from a re-entrant eave (e.g. a dormer).
        # Attach both ends independently, using the surveyed footprint and image-supported creases.
        for path, _ in axes.lines(1, 14):
            for a, b in (path, path[::-1]):
                start = snapped(a, 0.85)
                if start is not None and np.linalg.norm(b - start) * g > 1:
                    rooted.append((start, b))

        def arrivals(p, direction):
            options = []
            a = snapped(p, 0.90)
            if a is not None:
                options.append((a, []))
            probe = LineString((p - direction * 0.85 / g, p + direction * 1.65 / g))
            cross = boundaries.intersection(probe)
            for part in getattr(cross, "geoms", (cross,)):
                if part.geom_type == "Point" and not part.is_empty:
                    a = np.array(part.coords[0])
                    if not any(np.linalg.norm(a - k) * g < 0.12 for k, _ in options):
                        options.append((a, []))
            for start, tip in sorted(rooted, key=lambda q: np.linalg.norm(q[1] - p))[:4]:
                if (
                    np.linalg.norm(tip - p) * g < 0.95
                    and abs(unit(start - tip) @ direction) < 0.89
                    and inside.covers(LineString((start, tip)))
                ):
                    options.append((tip, [start]))
            return options[:3]

        from itertools import chain

        paths = chain(axes.proposals(g, photo), slopes.paths() if slopes is not None else ())
        for line, source in paths:
            u = unit(line[1] - line[0])
            for a, head in arrivals(line[0], -u):
                for b, tail in arrivals(line[1], u):
                    offer(a, b, source, tail, head=head)
        if slopes is not None:
            for line, loop in slopes.face_edges(roof):
                # The same estimated plane supplies the rest of the face perimeter.
                # This closes a dormer island even if neither end reaches the old graph.
                offer(*line, "plane boundary", [*loop[2:], loop[0]])
                u = unit(line[1] - line[0])
                for a, head in arrivals(line[0], -u):
                    for b, tail in arrivals(line[1], u):
                        offer(a, b, "plane boundary", tail, head=head)
    return list(result.values()), recess


def attach(graph, row, roof, g, score):
    """Split the crossed faces and preserve a single physical stroke as its neighbours change."""
    if row.get("change"):
        target = row["change"]
        lines = list(graph["lines"])
        for i, prior in enumerate(lines):
            if prior["id"] == target and prior["kind"] in ("hip", "ridge"):
                lines[i] = {
                    **prior,
                    "kind": "valley",
                    "previousKind": prior["kind"],
                    "source": "opposing roof slopes",
                    "score": round(float(score), 4),
                }
                return {**graph, "lines": lines}
        return None
    a, b = np.asarray(row["points"])
    line = LineString([a, b])
    if not roof.buffer(0.012 / g).covers(line):
        return None
    # A new valley may end on a crease. Crossing an existing crease away from a junction is unsupported.
    margin = min(line.length * 0.14, 0.29 / g)
    middle = LineString([line.interpolate(margin), line.interpolate(line.length - margin)])
    for prior in graph["lines"]:
        other = LineString(prior["points"])
        if middle.crosses(other) or line.intersection(
            other.buffer(0.22 / g, cap_style="flat")
        ).length > 0.52 * min(line.length, other.length):
            return None
    route = np.asarray([*reversed(row.get("head", [])), a, b, *row["tail"]], float)
    if len(route) > 2 and not roof.buffer(0.035 / g).covers(LineString(route)):
        return None
    cut = route.copy()
    if np.linalg.norm(route[-1] - route[0]) * g > 1e-6:
        cut[0] -= unit(route[1] - route[0]) * 0.04 / g
        cut[-1] += unit(route[-1] - route[-2]) * 0.04 / g
    cutter = LineString(cut)
    tag = key_for(row["points"])
    faces, shapes = [], []
    for f in graph["roofFaces"]:
        poly = Polygon(f["ring"], f["holes"])
        parts = polygons(split(poly, cutter)) if poly.intersects(cutter) else [poly]
        for i, p in enumerate(sorted(parts, key=lambda v: -v.area)):
            if p.area * g * g < 1e-6:
                continue
            label = f["id"] if not i else f["id"] + "/" + tag + "-" + str(i)
            faces.append({**face_data(p, i, g), "id": label} if len(parts) > 1 else f)
            rings = [p.exterior, *p.interiors]
            shapes.append(
                (label, p, p.boundary, np.concatenate([np.asarray(h.coords[:-1]) for h in rings]))
            )
    new = dict(
        id="aerial-valley-" + tag,
        kind="valley",
        points=row["points"],
        source="aerial valley",
        score=round(float(score), 4),
    )
    lines = []
    for r in [*graph["lines"], new]:
        spans = face_path(LineString(r["points"]), shapes, g)
        if not spans:
            return None
        # An interior point of a continuous crease must stay on the roof interior.
        # A line grazing a concave corner touches the eave between two face pairs.
        if any(roof.boundary.distance(Point(pts[1])) * g <= 0.001 for pts, _ in spans[:-1]):
            return None
        obj = {k: v for k, v in r.items() if k not in ("faces", "faceSpans")}
        if len(spans) == 1:
            obj["faces"] = spans[0][1]
        else:
            obj["faceSpans"] = [
                dict(id=r["id"] + f"-span-{i + 1}", points=p, faces=fs)
                for i, (p, fs) in enumerate(spans)
            ]
        lines.append(obj)
    return {**graph, "lines": lines, "roofFaces": faces}
