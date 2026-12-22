"""Locate eave corners at the meeting of two sides and test short returns for cast shadow."""

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import nearest_points

from .intersecting_pitch_evidence import cross, units
from .roof_boundary_guidance import _sample

VERSION = "photographed-eave-corners-v1"


def side_measurement(rgb, a, b, normal, g, eligible):
    length = np.linalg.norm(b - a) * g
    mid = a + np.linspace(0.14, 0.86, int(np.clip(length / (1.4 * g), 9, 61)))[:, None] * (b - a)
    radii = np.arange(-1.9, 1.31, 0.08)
    xy = mid[:, None] + radii[None, :, None] * normal / g
    h, w = rgb.shape[:2]
    xy = xy[((xy >= 0) & (xy < [w - 1, h - 1])).all(axis=(1, 2))]
    if len(xy) < 7:
        return False, None
    samples = _sample(rgb, xy)
    z = samples.mean(2)

    def values(lo, hi):
        return np.median(z[:, (radii >= lo) & (radii < hi)], axis=1)

    inside = values(-1.86, -1.48)
    outer = values(0.37, 0.84)
    close = abs(values(-0.36, -0.12) - values(0.02, 0.32))
    visible = bool(np.mean(close >= 9) > 0.56)
    if not eligible:
        return visible, None
    options = []
    for d in radii[(radii >= -1.38) & (radii <= -0.43)]:
        top, band = values(d - 0.36, d - 0.08), values(d + 0.16, -0.04)
        near = values(d + 0.10, d + 0.32)
        edge = top - near
        support = (edge > 13) & (top - band > 16) & (outer - band > 16) & (abs(top - inside) < 35)
        halves = [m.mean() for m in np.array_split(support, 2)]
        if min(halves) < 0.60:
            continue
        # The darker return must persist up to the old edge. An isolated solar
        # frame, bright fascia lip or dark patch on the roof cannot move a side.
        if np.median(values(-0.24, -0.04) - band) > 13:
            continue
        score = np.median(edge) * min(halves)
        options.append((score, float(d), float(support.mean())))
    return visible, max(options, default=None)


def locate(photo, roof, g):
    points = np.asarray(roof.exterior.coords[:-1], float)
    n = len(points)
    if not 3 <= n <= 160 or not 0.025 <= g <= 0.45 or not box(0, 0, *photo.size).covers(roof):
        return None
    sides = np.roll(points, -1, axis=0) - points
    sizes = np.linalg.norm(sides, axis=1) * g
    if min(sizes) < 1e-6:
        return None
    sign = 1 if roof.exterior.is_ccw else -1
    axes = units(sides)
    normals = axes[:, ::-1] * [sign, -sign]
    turns = cross(np.roll(axes, 1, axis=0), axes) * sign
    rgb = np.asarray(photo.convert("RGB"))
    evidence = []
    for i in range(n):
        j = (i + 1) % n
        eligible = (
            turns[i] * turns[j] < -0.66
            and 1.45 <= sizes[i] <= 8
            and min(sizes[i - 1], sizes[j]) >= 1.4
        )
        evidence.append(side_measurement(rgb, points[i], points[j], normals[i], g, eligible))
    shifts = np.zeros(n)
    moved = []
    for i, (_, offer) in enumerate(evidence):
        if offer is None or not (evidence[i - 1][0] and evidence[(i + 1) % n][0]):
            continue
        score, d, share = offer
        if score >= 17:
            shifts[i] = d / g
            moved.append(dict(edge=i, inwardM=round(-d, 3), support=round(share, 3)))
    adjusted = points.copy()
    for i in range(n):
        if shifts[i - 1] or shifts[i]:
            matrix = normals[[i - 1, i]]
            if abs(np.linalg.det(matrix)) < 0.35:
                return None
            adjusted[i] += np.linalg.solve(matrix, shifts[[i - 1, i]])
    revised = Polygon(adjusted, roof.interiors)
    if (
        not revised.is_valid
        or revised.is_empty
        or not roof.buffer(0.002 / g).covers(revised)
        or revised.area < 0.88 * roof.area
    ):
        adjusted, moved = points, []
    marks = []
    for i, pt in enumerate(adjusted):
        if abs(turns[i]) < 0.30:
            continue
        delta = np.linalg.norm(points[i] - pt) * g
        status = (
            "shadow-correction"
            if delta > 0.01
            else ("visible" if evidence[i - 1][0] and evidence[i][0] else "uncertain")
        )
        marks.append(
            dict(
                vertex=i,
                point=pt.round(6).tolist(),
                original=points[i].tolist(),
                kind="inside" if turns[i] < 0 else "outside",
                status=status,
            )
        )
    return dict(
        version=VERSION,
        corners=marks,
        moved=moved,
        ring=adjusted.round(6).tolist(),
        holes=[list(map(list, h.coords[:-1])) for h in roof.interiors],
    )


def fit(graph, roof, g, marks, *, locked=False):
    """Apply a local side correction to every incident line and face with the same vertex map."""
    if not marks:
        return graph
    basis = np.asarray(roof.exterior.coords[:-1])
    if (
        locked
        or graph.get("heightSource")
        or graph.get("roofAttachments")
        or graph.get("geometry_reviewed")
        or graph.get("roof_line_edits")
        or graph.get("source") in ("human", "reviewer")
        or not marks["moved"]
    ):
        return {**graph, "eaveKeypoints": {**marks, "applied": False}}
    revised = Polygon(marks["ring"], marks["holes"])
    ring = np.asarray(marks["ring"])
    changed = [m["edge"] for m in marks["moved"]]
    snap = {}
    endpoints = {}
    for row in graph["lines"]:
        for xy in row["points"]:
            key = tuple(np.round(xy, 6))
            endpoints.setdefault(key, []).append(row["kind"])
    for corner in marks["corners"]:
        if corner["status"] != "shadow-correction":
            continue
        target = np.array(corner["point"])
        kind = "valley" if corner["kind"] == "inside" else "hip"
        # A line whose only incident fold is a valley (or hip) can end at its
        # own photographed corner. Interior junctions retain all of their arms.
        possible = [
            xy
            for xy, roles in endpoints.items()
            if roles == [kind] and np.linalg.norm(np.asarray(xy) - target) * g <= 0.38
        ]
        if len(possible) == 1:
            snap[possible[0]] = target.tolist()

    def point(xy):
        key = tuple(np.round(xy, 6))
        if key in snap:
            return snap[key]
        p = Point(xy)
        for i in changed:
            j = (i + 1) % len(ring)
            line = LineString(basis[[i, j]])
            if line.distance(p) * g < 0.004:
                t = line.project(p, normalized=True)
                return (ring[i] * (1 - t) + ring[j] * t).round(6).tolist()
        if not revised.covers(p):
            return np.round(nearest_points(revised, p)[0].coords[0], 6).tolist()
        return xy

    def line(q):
        out = {**q, "points": [point(p) for p in q["points"]]}
        if "faceSpans" in q:
            out["faceSpans"] = [line(s) for s in q["faceSpans"]]
        return out

    def face(f):
        shell = [point(p) for p in f["ring"]]
        holes = [[point(p) for p in h] for h in f.get("holes", [])]
        return {
            **f,
            "ring": shell,
            "holes": holes,
            "areaM2": round(Polygon(shell, holes).area * g * g, 3),
        }

    from .roof_form_router import envelope_ok

    adjusted = {
        **graph,
        **{
            key: [line(q) for q in graph[key]]
            for key in ("lines", "visibleSeams", "terraceSteps", "terraceReview")
            if key in graph
        },
        "apexes": [{**a, "point": point(a["point"])} for a in graph.get("apexes", [])],
        "roofFaces": [face(f) for f in graph.get("roofFaces", [])],
    }
    shapes = [Polygon(f["ring"], f["holes"]) for f in adjusted["roofFaces"]]
    ok = (
        all(s.is_valid and s.area > 0 for s in shapes)
        and all(LineString(q["points"]).length > 0 for q in adjusted.get("lines", []))
        and envelope_ok(adjusted, revised, g)
    )
    return {**(adjusted if ok else graph), "eaveKeypoints": {**marks, "applied": ok}}
