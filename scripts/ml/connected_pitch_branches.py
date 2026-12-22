"""Close individual drainage branches against existing faces along adjacent pitched creases."""

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, unary_union

from . import native_valley_model as parent
from .roof_hipped_surface import Observation
from .roof_junction_completion import proximity
from .roof_wing_channel_geometry import key_for
from .roof_wing_layout_model import valid


def arrivals(endpoint, opposite, neighbors, borders, g):
    p = np.asarray(endpoint)
    origin = Point(p)
    if borders.distance(origin) * g < 0.025:
        return [(p.tolist(), [])]
    choices = []
    if borders.distance(origin) * g < 0.30:
        snap = nearest_points(origin, borders)[1]
        choices.append((list(snap.coords[0]), []))
    # Follow real adjacent layout edges to their first intersection with an old face.
    todo = [(endpoint, [opposite, endpoint], 0.0)]
    reached = []
    while todo:
        current, visited, distance = todo.pop()
        for nxt in neighbors.get(current, ()):
            if nxt in visited:
                continue
            edge = LineString([current, nxt])
            hit = edge.intersection(borders)
            stops = []
            if not hit.is_empty:
                for part in getattr(hit, "geoms", [hit]):
                    if part.geom_type == "Point":
                        stops.append(tuple(part.coords[0]))
                    elif part.geom_type == "LineString":
                        stops.extend((tuple(part.coords[0]), tuple(part.coords[-1])))
            if stops:
                first = min(stops, key=lambda a: np.linalg.norm(np.subtract(a, current)))
                length = np.linalg.norm(np.subtract(first, current)) * g
                if distance + length <= 12 and length > 0.015:
                    reached.append((distance + length, [*visited[2:], first]))
                continue
            if len(visited) < 5 and distance + edge.length * g < 12:
                todo.append((nxt, [*visited, nxt], distance + edge.length * g))
    for _, route in sorted(reached, key=lambda x: (x[0], x[1]))[:2]:
        choices.append((list(endpoint), [list(a) for a in route]))
    return choices


def branches(image, roof, g, graph, options):
    if not options or not graph["roofFaces"]:
        return []
    borders = unary_union([Polygon(f["ring"], f["holes"]).boundary for f in graph["roofFaces"]])
    rows = {}
    for candidate, _, variant in options:
        neighbors = {}
        for q in candidate["lines"]:
            a, b = map(tuple, q["points"])
            neighbors.setdefault(a, []).append(b)
            neighbors.setdefault(b, []).append(a)
        for q in candidate["lines"]:
            if q["kind"] != "valley":
                continue
            a, b = map(tuple, q["points"])
            if np.linalg.norm(np.subtract(a, b)) * g < 0.85:
                continue
            left, right = (
                arrivals(a, b, neighbors, borders, g),
                arrivals(b, a, neighbors, borders, g),
            )
            for p, head in left:
                for end, tail in right:
                    spec = dict(points=[p, end], head=head, tail=tail, sources=["connected pitch"])
                    tag = tuple(
                        sorted(tuple(k) for k in np.rint(np.array(spec["points"]) * g / 0.16))
                    )
                    item = rows.setdefault(tag, dict(routes=[], variants=set()))
                    if spec not in item["routes"]:
                        item["routes"].append(spec)
                    item["variants"].add(variant)
    if not rows:
        return []
    feasible = []
    for item in rows.values():
        for spec in item["routes"]:
            result = parent.base.geometry.attach(graph, spec, roof, g, 0.5)
            if result is not None and valid(result, roof, g):
                feasible.append((spec, len(item["variants"]), result))
                break
    if not feasible:
        return []
    paths = np.array([spec["points"] for spec, _, _ in feasible])
    d = paths[:, 1] - paths[:, 0]
    size = np.linalg.norm(d, axis=1).clip(1e-8) * g
    n = d[:, ::-1] * [-1, 1] / size[:, None]
    reader = parent.optical.Reader(image, roof, g)
    data, c = reader.inputs(paths)
    native = parent.optical.probabilities(data, c)
    slopes = reader.field.profiles(paths)
    photo = Observation(image, roof, g, None)
    rgb = photo.features(paths[:, 0], paths[:, 1])[0]
    side = [
        photo.features(paths[:, 0] + n * t, paths[:, 1] + n * t)[0][:, 0] for t in (-0.72, 0.72)
    ]
    old = [
        [q["points"] for q in graph["lines"] if q["kind"] == k] for k in ("ridge", "hip", "valley")
    ]
    nearby = [proximity(paths, ref, g) for ref in old]
    geometry = []
    for (s, agree, _), path in zip(feasible, paths, strict=True):
        distal = sorted(roof.boundary.distance(Point(p)) * g for p in path)
        supports = [
            np.linalg.norm(np.diff(np.asarray([p, *route]), axis=0), axis=1).sum() * g
            for p, route in zip(path, [s["head"], s["tail"]], strict=True)
        ]
        geometry.append(
            [
                *distal,
                *sorted(supports),
                agree,
                np.log1p(roof.area * g * g),
                roof.area / roof.convex_hull.area,
                len(graph["roofFaces"]),
                *map(len, old),
            ]
        )
    x = np.column_stack(
        [size, geometry, native, c, slopes, rgb, rgb[:, 0] - np.mean(side, axis=0), *nearby]
    )
    return [(s, f, result) for (s, _, result), f in zip(feasible, x, strict=True)]


def draw(graph, rows, weights, cut):
    if not rows or cut is None:
        return graph, []
    pred = parent.base.estimate([x for _, x, _ in rows], weights)
    scores = 0.8 * pred[:, 0] + 0.2 * pred[:, 1] - 0.28 * pred[:, 2]
    i = int(np.argmax(scores))
    if scores[i] < cut:
        return graph, []
    q, _, result = rows[i]
    lines = [
        *result["lines"][:-1],
        {
            **result["lines"][-1],
            "source": "connected pitch valley",
            "score": round(float(scores[i]), 4),
        },
    ]
    return {**result, "lines": lines}, [
        dict(action="add", lineId="aerial-valley-" + key_for(q["points"]))
    ]
