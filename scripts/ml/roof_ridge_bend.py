"""Trace a change of ridge bearing on the native photo and move its shared face boundary."""

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon


def axes(p):
    delta = p[1] - p[0]
    t = delta / max(np.linalg.norm(delta), 1e-8)
    return t, np.array([-t[1], t[0]])


def hypotheses(p, g):
    t, n = axes(p)
    length = np.linalg.norm(p[1] - p[0]) * g
    if length < 3.0 or length > 16:
        return np.empty((0, 2)), np.empty((0, 2))
    design = [
        (u, s * d)
        for u in (0.34, 0.42, 0.5, 0.58, 0.66)
        for d in np.arange(0.20, min(1.21, length * 0.14) + 1e-5, 0.12)
        for s in (-1, 1)
        if min(u, 1 - u) * length >= 1.25
    ]
    uv = np.asarray(design).reshape(-1, 2)
    return p[0] + uv[:, :1] * (p[1] - p[0]) + uv[:, 1:] * n / g, uv


def sample(image, xy):
    shape = xy.shape[:-1]
    pts = xy.astype(np.float32).reshape(-1, 2)
    # OpenCV remap has a signed 16-bit size limit in each dimension.
    chunks = [
        cv2.remap(
            image, s[:, 0:1], s[:, 1:2], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ).reshape(-1, 3)
        for s in np.array_split(pts, max(1, (len(pts) + 29999) // 30000))
    ]
    return np.concatenate(chunks).reshape(*shape, 3).astype(np.float32) / 255


def optical(image, p, vertices, g, warp=None):
    lines = np.stack(
        [np.broadcast_to(p[0], vertices.shape), vertices, np.broadcast_to(p[1], vertices.shape)], 1
    )
    a, v = lines[:, :-1], np.diff(lines, axis=1)
    t = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
    n = np.stack([-t[..., 1], t[..., 0]], -1)
    along = np.linspace(0.09, 0.91, 15)
    widths = np.array([-0.80, -0.48, -0.28, -0.14, 0, 0.14, 0.28, 0.48, 0.80])
    xy = (
        a[:, :, None, None]
        + v[:, :, None, None] * along[None, None, :, None, None]
        + n[:, :, None, None] * widths[None, None, None, :, None] / g
    )
    if warp is not None:
        # Inverse warp evaluates a known training deformation at original photo pixels.
        centre, unit, normal, length, fraction, displacement = warp
        s = (xy - centre) @ unit / length
        envelope = np.maximum(0, np.minimum(s / fraction, (1 - s) / (1 - fraction)))
        xy -= envelope[..., None] * displacement * normal
    rgb = sample(image, xy)
    gray = rgb.mean(axis=-1)
    values = []
    for left, right in ((3, 5), (2, 6), (1, 7), (0, 8)):
        cap = gray[..., 4] - (gray[..., left] + gray[..., right]) / 2
        step = rgb[..., left, :] - rgb[..., right, :]
        change = np.linalg.norm(step, axis=-1)
        # Signed ridge cap, achromatic edge, directional consistency and continuity.
        values.extend(
            [
                cap.mean(2),
                np.quantile(cap, 0.25, axis=2),
                np.abs(cap).mean(2),
                change.mean(2),
                np.linalg.norm(step.mean(2), axis=-1),
            ]
        )
    v = np.stack(values, axis=2)
    return np.column_stack([v.mean(1), v.min(1)])


def features(image, p, g, warp=None):
    vertices, uv = hypotheses(p, g)
    if not len(vertices):
        return vertices, uv, np.empty((0, 0))
    fractions, inv = np.unique(uv[:, 0], return_inverse=True)
    straight = p[0] + fractions[:, None] * (p[1] - p[0])
    values = optical(image, p, np.concatenate([straight, vertices]), g, warp=warp)
    ref, obs = values[inv], values[len(straight) :]
    return (
        vertices,
        uv,
        np.column_stack(
            [obs, obs - ref, ref, np.abs(uv[:, 1]), np.abs(0.5 - uv[:, 0]), np.full(len(obs), g)]
        ),
    )


def eligible(graph, q, roof, g):
    if q["kind"] != "ridge" or len(q.get("faces", [])) != 2:
        return False
    p = np.asarray(q["points"])
    length = np.linalg.norm(p[1] - p[0]) * g
    if not 3 <= length <= 16:
        return False
    # A short wing branching from a major crest and ending at a gable offers
    # two independent anchors. A lone straight crest has no such support.
    for i, v in enumerate(p):
        if roof.boundary.distance(Point(p[1 - i])) * g > 0.45:
            continue
        attached = [
            line
            for line in graph["lines"]
            if line["id"] != q["id"]
            and np.linalg.norm(np.asarray(line["points"]) - v, axis=1).min() * g < 0.08
        ]
        if (
            sum(line["kind"] == "ridge" for line in attached) >= 1
            and sum(line["kind"] == "valley" for line in attached) >= 1
        ):
            return True
    return False


def deformed_face(face, p, knee, g):
    """Preserve the old plane's heights at mesh vertices while moving their XY on the seam."""
    old = Polygon(face["ring"], face["holes"])
    line = LineString(p)
    if line.intersection(old.boundary.buffer(0.015 / g)).length < 0.995 * line.length:
        return None
    unit, _ = axes(p)
    length = np.linalg.norm(p[1] - p[0])
    f = np.dot(knee - p[0], unit) / length
    mid = p[0] + f * (p[1] - p[0])
    delta = knee - mid

    def move(v):
        u = (v - p[0]) @ unit / length
        if -0.00001 <= u <= 1.00001 and line.distance(Point(v)) * g < 0.001:
            return v + delta * max(0, min(u / f, (1 - u) / (1 - f)))
        return v

    def insert(ring):
        out = []
        for a, b in zip(ring, np.roll(ring, -1, axis=0), strict=True):
            out.append(a)
            if (
                LineString([a, b]).distance(Point(mid)) * g < 0.0001
                and min(np.linalg.norm(a - mid), np.linalg.norm(b - mid)) * g > 0.0001
            ):
                out.append(mid)
        return np.array(out)

    rings = [insert(r) for r in [face["ring"], *face["holes"]]]
    warped = [np.asarray([move(v) for v in r]).round(6).tolist() for r in rings]
    polygon = Polygon(warped[0], warped[1:])
    if not polygon.is_valid or polygon.area * g * g < 0.04:
        return None
    surface = []
    # A bent shared edge cannot be the intersection of two single planes.
    # Store the piecewise-planar support of each incident logical face.
    if "planeGradient" in face and "heightReferencePixel" in face and "relativeHeightM" in face:
        mesh = shapely.constrained_delaunay_triangles(Polygon(rings[0], rings[1:]))

        def cross(a):
            return np.linalg.det(np.stack([a[1] - a[0], a[2] - a[0]]))

        for tri in mesh.geoms:
            xy = np.array(tri.exterior.coords[:3])
            new = np.array([move(v) for v in xy])
            if cross(new) * cross(xy) <= 0:
                return None
            z = (
                face["relativeHeightM"]
                + (xy - np.array(face["heightReferencePixel"]))
                @ np.array(face["planeGradient"])
                * g
            )
            surface.append(np.column_stack([new, z]).round(6).tolist())
    result = {
        k: v
        for k, v in face.items()
        if k
        not in (
            "planeGradient",
            "slopeDeg",
            "heightReferencePixel",
            "relativeHeightM",
            "surfaceTriangles",
        )
    }
    result.update(ring=warped[0], holes=warped[1:], areaM2=round(polygon.area * g * g, 3))
    if surface:
        result["surfaceTriangles"] = surface
    return result


def apply(graph, q, knee, g):
    p = np.asarray(q["points"])
    adjacent = {f["id"]: f for f in graph["roofFaces"] if f["id"] in q["faces"]}
    if len(adjacent) != 2 or any("surfaceTriangles" in f for f in adjacent.values()):
        return None
    old_edge = LineString(p)
    station = old_edge.project(Point(knee), normalized=True)
    if not 0.05 < station < 0.95 or old_edge.distance(Point(knee)) * g < 0.08:
        return None
    # Preserve a junction already used by another line or summit in the
    # interior of this edge. End anchors remain fixed by the deformation.
    other_points = [v for line in graph["lines"] if line["id"] != q["id"] for v in line["points"]]
    other_points.extend(a["point"] for a in graph.get("apexes", []))
    if any(
        old_edge.distance(Point(v)) * g < 0.025 and np.linalg.norm(p - v, axis=1).min() * g > 0.035
        for v in other_points
    ):
        return None
    changed = {k: deformed_face(f, p, knee, g) for k, f in adjacent.items()}
    if any(f is None for f in changed.values()):
        return None

    def shape(f):
        return Polygon(f["ring"], f["holes"])

    old = shapely.union_all([shape(f) for f in adjacent.values()])
    pieces = [shape(f) for f in changed.values()]
    new = shapely.union_all(pieces)
    if (
        old.symmetric_difference(new).area + sum(s.area for s in pieces) - new.area
    ) * g * g > 0.0001:
        return None
    bend = np.asarray(knee).round(6).tolist()
    spans = [
        {**q, "id": q["id"] + "-bend-" + str(i + 1), "points": pts}
        for i, pts in enumerate(([q["points"][0], bend], [bend, q["points"][1]]))
    ]
    return {
        **graph,
        "roofFaces": [changed.get(f["id"], f) for f in graph["roofFaces"]],
        "lines": [
            s for line in graph["lines"] for s in (spans if line["id"] == q["id"] else [line])
        ],
    }


def cap_candidates(uv, x, weights):
    # Symmetric radiometric evidence along both arms, from ridge cap to roof tile.
    weights = np.asarray(weights)
    cap = x[:, [0, 5, 10, 15]] @ weights
    gain = x[:, [40, 45, 50, 55]] @ weights
    side = 1 if cap[uv[:, 1] > 0].max() >= cap[uv[:, 1] < 0].max() else -1
    indices = np.flatnonzero(uv[:, 1] * side > 0)
    best = indices[np.argmax(cap[indices])]
    # Subpixel consensus across neighbouring cap traces stabilises the bend's station.
    mass = np.exp((cap[indices] - cap[best]) / 0.008)
    centre = np.average(uv[indices], axis=0, weights=mass)
    j = indices[
        np.argmin(
            ((uv[indices, 0] - centre[0]) / 0.09) ** 2 + ((uv[indices, 1] - centre[1]) / 0.13) ** 2
        )
    ]
    return j, float(min(cap[best], gain[best] * 1.8))


def crest_junction(graph, q, roof, g):
    if not eligible(graph, q, roof, g):
        return False
    p = np.asarray(q["points"])
    tangent = axes(p)[0]
    for i, end in enumerate(p):
        if roof.boundary.distance(Point(p[1 - i])) * g > 0.45:
            continue
        directions = []
        for other in graph["lines"]:
            if other["kind"] != "ridge" or other["id"] == q["id"]:
                continue
            pair = np.array(other["points"])
            if np.linalg.norm(pair - end, axis=1).min() * g < 0.08:
                v = pair[np.linalg.norm(pair - end, axis=1).argmax()] - end
                directions.append(v / max(1e-8, np.linalg.norm(v)))
        if any(
            a @ b < -0.91 and max(abs(a @ tangent), abs(b @ tangent)) < 0.72
            for j, a in enumerate(directions)
            for b in directions[:j]
        ):
            return True
    return False
