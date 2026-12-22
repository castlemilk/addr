"""A projecting gable contributes two valleys and one ridge meeting at the same point."""

import numpy as np
from shapely import union_all
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import split

from . import roof_segment_model as segments
from .roof_wing_channel_geometry import coordinates, key_for, unit


def wings(roof, g):
    simple = orient(roof.simplify(0.18 / g, preserve_topology=True), sign=1)
    p = np.asarray(simple.exterior.coords[:-1])
    if len(p) < 6:
        return
    sides = np.roll(p, -1, axis=0) - p
    u = sides / np.maximum(1e-7, np.linalg.norm(sides, axis=1))[:, None]
    prev = np.roll(u, 1, axis=0)
    turn = prev[:, 0] * u[:, 1] - prev[:, 1] * u[:, 0]
    for i in np.flatnonzero(turn < -0.54):
        for offset in (3, 4, 5):
            ix = (i + np.arange(offset + 1)) % len(p)
            if turn[ix[-1]] >= -0.54 or (turn[ix[1:-1]] < -0.45).any():
                continue
            a, b, c, d = p[ix[[0, 1, -2, -1]]]
            t = unit(d - a)
            n = t[::-1] * [-1, 1]
            ext = (p[ix[1:-1]] - (a + d) / 2) @ n
            if ext.mean() < 0:
                n = -n
                ext = -ext
            width = np.linalg.norm(d - a) * g
            if not 1.35 < width < 18 or ext.min() * g < 0.50 or ext.min() < 0.45 * ext.max():
                continue
            if max(abs((b - a) @ t), abs((c - d) @ t)) * g > max(0.5, 0.25 * width):
                continue
            front = (a + d) / 2 + n * np.median(ext)
            if not roof.buffer(0.18 / g).covers(Point((front + (a + d) / 2) / 2)):
                continue
            yield a, d, t, n, front, width


def layouts(roof, g):
    for a, d, t, n, front, width in wings(roof, g):
        mid = (a + d) / 2
        for depth in (0.29, 0.42, 0.50, 0.63, 0.83, 1.06):
            for shift in (0.0, -0.1, 0.1) if depth in (0.42, 0.63) else (0.0,):
                j = mid + t * shift * width / g - n * depth * width / g
                tip = front + t * shift * width / g
                if roof.contains(Point(j)) and roof.boundary.distance(Point(j)) * g > 0.55:
                    yield np.array([a, j, d, tip])


def face_path(line, faces, g):
    pts = np.array(line.coords)[[0, -1]]
    v = unit(pts[1] - pts[0])
    length = line.length
    tol = 0.015 / g
    ends = [0.0, length]
    nearby = []
    for name, _, border, vertices in faces:
        if border.distance(line) > tol:
            continue
        nearby.append((name, border))
        delta = vertices - pts[0]
        along = delta @ v
        across = abs(delta[:, 0] * v[1] - delta[:, 1] * v[0])
        ends.extend(along[(across < tol) & (along > tol) & (along < length - tol)])
    knots = [0.0]
    for end in sorted(ends[2:]):
        if end - knots[-1] > tol:
            knots.append(end)
    knots.append(length)
    spans = []
    for a, b in zip(knots[:-1], knots[1:], strict=True):
        one = Point(pts[0] + v * (0.78 * a + 0.22 * b))
        two = Point(pts[0] + v * (0.22 * a + 0.78 * b))
        owners = sorted(
            (max(border.distance(one), border.distance(two)), name) for name, border in nearby
        )
        if len(owners) < 2 or owners[1][0] > tol:
            return None
        pair = sorted([owners[0][1], owners[1][1]])
        if spans and spans[-1][2] == pair:
            spans[-1][1] = b
        else:
            spans.append([a, b, pair])
    return [(np.array([pts[0] + v * a, pts[0] + v * b]).round(6).tolist(), f) for a, b, f in spans]


def drawing(roof, g, graph, layout):
    a, j, d, tip = np.asarray(layout)
    left, right = unit(a - j), unit(d - j)
    shell = LineString([a + left * 0.36 / g, j, d + right * 0.36 / g])
    parts = segments.polygons(split(roof, shell))
    if len(parts) != 2:
        return None
    mid = Point(((a + d) / 2 + tip) / 2)
    wing = next((p for p in parts if p.covers(mid)), None)
    if wing is None or wing.area > 0.63 * roof.area or wing.area * g * g < 3.0:
        return None
    axis = unit(tip - j)
    ridge = LineString([j - axis * 0.015 / g, tip + axis * 2.5 / g])
    leaves = segments.polygons(split(wing, ridge))
    if len(leaves) != 2 or min(c.area for c in leaves) * g * g < 1.0:
        return None
    tag = key_for(layout)
    faces = []

    def append(name, poly):
        if not poly.is_valid or poly.area * g * g < 0.012:
            return False
        vertices = np.concatenate(
            [np.asarray(r.coords[:-1]) for r in (poly.exterior, *poly.interiors)]
        )
        faces.append((name, poly, poly.boundary, vertices))
        return True

    for f in graph["roofFaces"]:
        old = Polygon(f["ring"], f["holes"])
        for i, p in enumerate(
            sorted(segments.polygons(old.difference(wing)), key=lambda q: -q.area)
        ):
            if p.area * g**2 < 1e-7:
                continue
            if not append(f["id"] if i == 0 else f["id"] + "/" + tag + f"-{i}", p):
                return None
    for i, p in enumerate(leaves):
        if not append("gable-" + tag + f"-{i}", p):
            return None
    if not faces:
        return None
    lines = []

    def add(line, row):
        if line.length * g < 0.20:
            return True
        spans = face_path(line, faces, g)
        if not spans:
            return False
        row = {k: v for k, v in row.items() if k not in ("faces", "faceSpans")}
        row["points"] = coordinates(line).round(6).tolist()
        if len(spans) == 1:
            row["faces"] = spans[0][1]
        else:
            row["faceSpans"] = [
                dict(id=row["id"] + f"-span-{i}", points=p, faces=f)
                for i, (p, f) in enumerate(spans)
            ]
        lines.append(row)
        return True

    for q in graph["lines"]:
        for i, seg in enumerate(segments.pieces(LineString(q["points"]).difference(wing))):
            if not add(seg, {**q, "id": q["id"] if i == 0 else q["id"] + f"-outside-{i}"}):
                return None
    new_paths = []
    for ix, (kind, end) in enumerate((("valley", a), ("valley", d), ("ridge", tip))):
        seg = LineString([j, end + unit(end - j) * (2.5 if kind == "ridge" else 0.36) / g])
        # GEOS can round the same diagonal in opposite directions when the two wing faces
        # are split. Intersect the ray with the outer roof and take its first eave.
        touching = [
            piece
            for piece in segments.pieces(seg.intersection(roof))
            if piece.distance(Point(j)) * g <= 0.005
        ]
        if not touching:
            return None
        ray = max(touching, key=lambda piece: piece.length)
        end_at = max(coordinates(ray), key=lambda p: np.dot(p - j, end - j))
        if np.linalg.norm(end_at - end) * g > (2.51 if kind == "ridge" else 0.37):
            return None
        if not add(
            LineString((j, end_at)),
            dict(id="gable-" + tag + f"-{ix}", kind=kind, source="projecting gable"),
        ):
            return None
        new_paths.append(lines[-1]["points"])
    outline = union_all([q[1] for q in faces])
    if (
        outline.symmetric_difference(roof).area + abs(sum(q[1].area for q in faces) - outline.area)
    ) * g * g > 0.005:
        return None
    peaks = [q for q in graph["apexes"] if not wing.contains(Point(q["point"]))]
    for k, pt in enumerate([j, new_paths[-1][-1]]):
        if all(np.linalg.norm(np.asarray(q["point"]) - pt) * g > 0.30 for q in peaks):
            peaks.append(
                dict(id="gable-" + tag + f"-peak-{k}", point=np.round(pt, 6).tolist(), score=0.5)
            )
    # Recreate unlabelled boundaries from the revised partition, including any surviving review seams.
    from .roof_fold_evidence import spans

    roof_faces = [
        {**segments.face_data(p, i, g), "id": name} for i, (name, p, *_) in enumerate(faces)
    ]
    gr = {**graph, "lines": lines, "roofFaces": roof_faces, "apexes": peaks}
    gr["visibleSeams"] = [
        dict(
            id="gable-border-" + key_for(p),
            kind="unclassified",
            points=p.round(6).tolist(),
            faces=[roof_faces[i]["id"], roof_faces[k]["id"]],
        )
        for p, i, k, old in spans(gr, g)
        if old is None
    ]
    gr["faceAudit"] = {**graph.get("faceAudit", {}), "uncertainBoundaries": len(gr["visibleSeams"])}
    return gr


def attributes(obs, layout, graph):
    a, j, d, f = layout
    g = obs.g
    paths = np.array([[j, a], [j, d], [j, f]])
    x = obs.matrix(paths)
    old = np.asarray([q["points"] for q in graph["lines"]]).reshape(-1, 2, 2)
    if len(old):
        from .roof_shape_valley_check import agreement

        cover = agreement(paths.tolist(), old.tolist(), g)
    else:
        cover = np.zeros(3)
    le = np.linalg.norm(paths[:, 1] - j, axis=1) * g
    # The two sloping valleys can be mirrored without changing the wing's identity.
    return np.r_[
        x[:2].min(0),
        x[:2].max(0),
        x[2],
        min(le[:2]),
        max(le[:2]),
        le[2],
        np.linalg.norm(d - a) * g,
        sorted(cover[:2]),
        cover[2],
        obs.roof.area * g * g,
        len(graph["lines"]),
        len(graph["roofFaces"]),
    ]
