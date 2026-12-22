"""Build a consistent set of pitching planes for stepped and oblique eaves."""

import numpy as np
from shapely import union_all
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import polygonize

from .roof_hipped_surface import Layout
from .roof_segment_model import face_data
from .roof_shape_model import valid_layout
from .valley_branches import _skeleton


def connected_layout(roof, g, tolerance):
    """Propagate each eave inward in metres. Keep shared junctions and the original perimeter."""
    if (
        roof.geom_type != "Polygon"
        or not roof.is_valid
        or roof.interiors
        or not 18 < roof.area * g**2 < 1200
    ):
        return None
    shell = orient(roof, sign=1)
    raw = np.asarray(shell.exterior.coords[:-1])
    simple = orient(shell.simplify(tolerance / g, preserve_topology=True), sign=1)
    rim = np.asarray(simple.exterior.coords[:-1])
    if not 5 <= len(rim) <= 38:
        return None
    eaves = np.roll(rim, -1, axis=0) - rim
    lengths = np.linalg.norm(eaves, axis=1)
    if min(lengths) * g < 0.12:
        return None
    unit = eaves / lengths[:, None]
    last = np.roll(unit, 1, axis=0)
    if np.min(last[:, 0] * unit[:, 1] - last[:, 1] * unit[:, 0]) > -0.10:
        return None
    arcs = _skeleton(simple, rim[0], g)
    if not len(arcs):
        return None
    # The solver and perimeter meet at identical nodes only after removing floating-point noise.
    positions = [tuple(p) for p in rim.round(6)]
    lookup = {p: i for i, p in enumerate(positions)}
    edges = set()
    for p, q in arcs.round(6):
        for v in (tuple(p), tuple(q)):
            if v not in lookup:
                lookup[v] = len(positions)
                positions.append(v)
        a, b = lookup[tuple(p)], lookup[tuple(q)]
        if a != b:
            edges.add(tuple(sorted((a, b))))
    xy = np.array(positions)
    perimeter = [(i, (i + 1) % len(rim)) for i in range(len(rim))]
    cells = list(polygonize([LineString(xy[[a, b]]) for a, b in [*perimeter, *sorted(edges)]]))
    if len(cells) != len(rim):
        return None
    incidence = {e: [] for e in edges}
    rings = [None] * len(rim)
    original_rims = [None] * len(rim)
    idx = np.linalg.norm(rim[:, None] - raw[None], axis=2).argmin(1)
    for cell in cells:
        ids = [lookup[p] for p in orient(cell, sign=1).exterior.coords[:-1]]
        anchors = [
            j
            for j, v in enumerate(ids)
            if v < len(rim) and ids[(j + 1) % len(ids)] == (v + 1) % len(rim)
        ]
        if len(anchors) != 1:
            return None
        j = anchors[0]
        ring = ids[j:] + ids[:j]
        a, b = ring[:2]
        if rings[a] is not None:
            return None
        rings[a] = ring
        original_rims[a] = raw[
            np.arange(idx[a], idx[a] + (idx[b] - idx[a]) % len(raw) + 1) % len(raw)
        ].tolist()
        for p, q in zip(ring[1:], [*ring[2:], a], strict=True):
            key = tuple(sorted((p, q)))
            if key not in incidence:
                return None
            incidence[key].append((a, p, q))
    if any(r is None for r in rings) or any(len(s) != 2 for s in incidence.values()):
        return None
    normals = unit[:, ::-1] * [-1, 1]
    arrival = np.zeros(len(xy))
    kinds, owners = [], []
    for e in sorted(edges):
        (i, a, b), (j, _, _) = incidence[e]
        tangent = xy[b] - xy[a]
        normal = tangent[::-1] * [-1, 1]
        inward = normal @ (normals[i] - normals[j]) > 0
        kinds.append("valley" if inward else "ridge" if normals[i] @ normals[j] < -0.94 else "hip")
        owners.append([i, j])
        arrival[list(e)] = (xy[list(e)] - rim[i]) @ normals[i] * g
    return Layout(
        xy, np.array(sorted(edges)), kinds, owners, rings, original_rims, [[] for _ in rim], arrival
    )


def drawing(layout, g, roof):
    graph = layout.drawing(layout.xy, g)
    if graph is None or not valid_layout(graph, roof, g):
        return None
    apexes = []
    for i in range(len(layout.rim), len(layout.xy)):
        touches = np.flatnonzero(np.any(layout.edges == i, axis=1))
        if not any(layout.kinds[e] == "ridge" for e in touches):
            continue
        neighbors = np.unique(layout.edges[touches])
        if np.max(layout.arrival[neighbors]) <= layout.arrival[i] + 0.12:
            apexes.append(dict(id=f"pitch-apex-{i}", point=layout.xy[i].tolist(), score=1.0))
    return {**graph, "apexes": apexes}


def dissolve_duplicate_faces(graph, omitted, roof, g):
    """Remove a thin spurious face only if every surviving crease keeps two different neighbors."""
    groups = {f["id"]: f["id"] for f in graph["roofFaces"]}
    for q in graph["lines"]:
        if q["id"] not in omitted:
            continue
        for span in q.get("faceSpans", [q]):
            pair = span.get("faces", [])
            if len(pair) != 2 or any(i not in groups for i in pair):
                return None
            left, right = sorted(groups[k] for k in pair)
            groups = {k: left if v == right else v for k, v in groups.items()}
    if len(set(groups.values())) == len(groups):
        return None
    lines = []
    for q in graph["lines"]:
        if q["id"] in omitted:
            continue
        parts = []
        for s in q.get("faceSpans", [q]):
            pair = sorted({groups[k] for k in s.get("faces", [])})
            if len(pair) != 2:
                return None
            if parts and parts[-1]["faces"] == pair:
                parts[-1]["points"] = [parts[-1]["points"][0], s["points"][1]]
            else:
                parts.append({**s, "faces": pair})
        clean = {k: v for k, v in q.items() if k not in ("faces", "faceSpans")}
        if len(parts) == 1:
            clean["faces"] = parts[0]["faces"]
        else:
            clean["faceSpans"] = parts
        lines.append(clean)
    faces = []
    for key in dict.fromkeys(groups.values()):
        members = [f for f in graph["roofFaces"] if groups[f["id"]] == key]
        if len(members) == 1:
            faces.append(members[0])
            continue
        cell = union_all([Polygon(f["ring"], f["holes"]) for f in members])
        if cell.geom_type != "Polygon" or not cell.is_valid:
            return None
        faces.append({**face_data(cell, len(faces), g), "id": key})
    result = {**graph, "roofFaces": faces, "lines": lines}
    spans = [s for q in lines for s in q.get("faceSpans", [q])]
    return result if valid_layout({**result, "lines": spans}, roof, g) else None
