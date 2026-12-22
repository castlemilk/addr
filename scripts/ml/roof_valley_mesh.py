"""Keep a straight valley incident to the correct two roof faces along each part of its length."""

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon


def supported(edges, shapes, g):
    borders = {uid: face.boundary.buffer(0.024 / g) for uid, face in shapes.items()}
    for q in edges:
        path = LineString(q["points"])
        owners = q.get("faces", [])
        if (
            len(owners) != 2
            or len(set(owners)) != 2
            or path.length * g <= 0.002
            or any(
                uid not in borders or path.intersection(borders[uid]).length < 0.991 * path.length
                for uid in owners
            )
        ):
            return False
    return True


def align(graph, roof, g, routes):
    """Node clipped ends in both face rings and deform only their shared boundary."""
    old, new = (np.asarray(part, float) for part in zip(*routes, strict=True))
    if np.max(np.linalg.norm(new - old, axis=2)) * g <= 1e-5:
        # A line can have several face owners even when its entire geometry is exact.
        # Verify the stored incident edges in place so existing mesh vertices stay pinned.
        route_keys = {frozenset(map(tuple, pair)) for pair in old}
        edges = [q for q in graph["lines"] if frozenset(map(tuple, q["points"])) in route_keys]
        owners = {uid for q in edges for uid in q.get("faces", [])}
        shapes = {
            f["id"]: Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"] if f["id"] in owners
        }
        return graph if len(edges) == len(routes) and supported(edges, shapes, g) else None
    origins = old[:, 0]
    vec = old[:, 1] - origins
    sq = np.sum(vec**2, axis=1)
    tol = 0.002 / g
    support = 0.024 / g  # Parent face edges are certified within this distance.
    if np.any(sq < tol**2):
        return None
    nodes = np.unique(old.reshape(-1, 2), axis=0)
    cache = {}

    def project(point):
        key = tuple(point)
        if key not in cache:
            p = np.asarray(point)
            t = np.clip(np.sum((p - origins) * vec, axis=1) / sq, 0, 1)
            distances = np.linalg.norm(origins + vec * t[:, None] - p, axis=1)
            i = int(distances.argmin())
            if distances[i] <= support:
                q = new[i, 0] + (new[i, 1] - new[i, 0]) * t[i]
                if np.linalg.norm(q - p) > tol and roof.boundary.distance(Point(p)) <= tol:
                    raise ValueError("Pinned footprint vertex")
                cache[key] = q.round(6).tolist()
            else:
                cache[key] = list(point)
        return cache[key]

    def ring(points):
        p = np.asarray(points)
        out = []
        for a, b in zip(p, np.roll(p, -1, axis=0), strict=True):
            out.append(project(a))
            v = b - a
            length = np.linalg.norm(v)
            if length < 2 * tol:
                continue
            along = (nodes - a) @ (v / length)
            use = (
                (along > tol)
                & (along < length - tol)
                & (np.linalg.norm(nodes - a - along[:, None] * v / length, axis=1) <= support)
            )
            for i in np.flatnonzero(use)[np.argsort(along[use])]:
                out.append(project(nodes[i]))
        return out

    shapes, faces = {}, []
    try:
        for face in graph["roofFaces"]:
            shell, holes = ring(face["ring"]), [ring(h) for h in face["holes"]]
            if shell != face["ring"] or holes != face["holes"]:
                if "surfaceTriangles" in face:
                    return None
                s = Polygon(shell, holes)
                if not s.is_valid or s.is_empty or s.area * g**2 <= 0.0001:
                    return None
                face = {**face, "ring": shell, "holes": holes, "areaM2": round(s.area * g**2, 3)}
            else:
                s = Polygon(shell, holes)
            faces.append(face)
            shapes[face["id"]] = s
        result = {**graph, "roofFaces": faces}
        for k in ("lines", "visibleSeams"):
            if k in graph:
                result[k] = [{**q, "points": [project(p) for p in q["points"]]} for q in graph[k]]
    except ValueError:
        return None
    union = shapely.union_all(list(shapes.values()))
    if (
        union.symmetric_difference(roof).area + sum(s.area for s in shapes.values()) - union.area
    ) * g**2 > 0.006:
        return None
    return result if supported(result["lines"], shapes, g) else None
