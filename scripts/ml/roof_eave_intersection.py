"""Complete a clipped eave intersection when two fascia runs and a hip agree."""

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon

from . import roof_interior_valleys as base
from .intersecting_pitch_evidence import cross, units


def evidence(edges, a, b, g, offset):
    """Fraction of an interval seen on aligned, nearby native-pixel segments."""
    u = units(b - a)
    size = np.linalg.norm(b - a)
    angle = abs(units(edges[:, 1] - edges[:, 0]) @ u)
    dist = abs(cross(edges - a, u)).mean(1) * g
    ok = (angle > np.cos(np.deg2rad(7))) & (dist < offset)
    if not ok.any():
        return 0.0
    x = (edges[ok] - a) @ u
    t = np.linspace(0, size, 101)
    return float(((x.min(1)[:, None] <= t) & (x.max(1)[:, None] >= t)).any(0).mean())


def corners(photo, roof, g):
    """Project along the building's own axes, independent of map rotation."""
    ring = np.array(roof.exterior.coords[:-1])
    if len(ring) < 5:
        return
    edges = cv2.createLineSegmentDetector().detect(
        cv2.cvtColor(np.asarray(photo.convert("RGB")), cv2.COLOR_RGB2GRAY)
    )[0]
    if edges is None:
        return
    edges = edges.reshape(-1, 2, 2)
    theta = base.RoofImage(photo, roof, g).axis
    axes = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    for k in range(len(ring)):
        a, b, c, d = np.roll(ring, 1 - k, axis=0)[:4]
        left, right = units(b - a), units(c - d)
        size = np.linalg.norm(b - c) * g
        if not 0.9 < size < 5.5 or min(np.linalg.norm(b - a), np.linalg.norm(c - d)) * g < 1.7:
            continue
        order = abs(axes @ left).argmax()
        u, v = axes[[order, 1 - order]]
        u = u * np.sign(u @ left)
        v = v * np.sign(v @ right)
        if min(u @ left, v @ right) < 0.992:
            continue
        # Anchor the long clean run. Using only a global average can
        # move this entire eave inwards and strand another hip.
        if np.linalg.norm(c - d) > np.linalg.norm(b - a):
            v = right
            u = units(u - v * (v @ u))
        else:
            u = left
            v = units(v - u * (u @ v))
        tip = a + ((d - a) @ u) * u
        added = np.array([(tip - b) @ u, (tip - c) @ v]) * g
        if min(added) < 0.32 * size or max(added) > 3.8:
            continue
        if np.any(tip < 0) or np.any(tip >= photo.size) or roof.covers(Point(tip)):
            continue
        depth = LineString([b, c]).distance(Point(tip)) * g
        if not 0.38 < depth < 2.35:
            continue
        # A visible diagonal is evidence for a real chamfer, even under foliage.
        if evidence(edges, b, c, g, 0.27) > 0.46:
            continue
        witnesses = [evidence(edges, a, b, g, 0.43), evidence(edges, c, d, g, 0.43)]
        if min(witnesses) < 0.24 or max(witnesses) < 0.5:
            continue
        new = np.delete(ring, (k + 1) % len(ring), axis=0)
        new[k if k + 1 < len(ring) else -1] = tip
        candidate = Polygon(new.round(6), roof.interiors)
        if (
            not candidate.is_valid
            or candidate.area <= roof.area
            or candidate.area > roof.area * 1.045
        ):
            continue
        if roof.difference(candidate).area > 0.006 * roof.area:
            continue
        spans = [
            (tip + ((q - tip) @ axis) * axis).round(6).tolist() for axis, q in ((u, b), (v, c))
        ]
        yield (
            candidate,
            dict(
                point=tip.round(6).tolist(),
                oldCut=[b.tolist(), c.tolist()],
                depthM=round(depth, 3),
                support=[round(z, 3) for z in witnesses],
                spans=spans,
            ),
        )


def continuation(graph, roof, fit, g):
    cut = LineString(fit["oldCut"])
    point = np.array(fit["point"])
    # Do not move an outlet, or disconnect a second line that ends on the cut.
    links = [
        (v, i)
        for v in [*graph["lines"], *graph.get("visibleSeams", [])]
        for i in (0, -1)
        if cut.distance(Point(v["points"][i])) * g < 0.4
    ]
    if len(links) != 1:
        return None
    hip, i = links[0]
    if hip["kind"] != "hip" or base.wings.protected(hip) or len(hip["points"]) != 2:
        return None
    old, start = np.array(hip["points"])[[i, -1 - i]]
    # Compare the *added* run as well. A long hip can still pass a
    # whole-line angle test while pointing away from this intersection.
    direction = units(old - start)
    if direction @ units(point - old) < 0.96 or direction @ units(point - start) < 0.989:
        return None
    extra = (np.linalg.norm(point - start) - np.linalg.norm(old - start)) * g
    if not 0.35 < extra < 2.8 or extra > 0.8 * np.linalg.norm(old - start) * g:
        return None
    path = list(hip["points"])
    path[i] = point.tolist()
    others = [q for q in graph["lines"] if q is not hip] + graph.get("visibleSeams", [])
    if base.pairs.folds.conflicts(np.array(path), others, g):
        return None
    if not all(
        roof.buffer(0.0005 / g).covers(LineString(q["points"]))
        for q in [*others, dict(points=path)]
    ):
        return None
    return {**hip, "points": path, "inferredUnderCanopy": True}, round(extra, 3)


def eligible(graph):
    border = graph.get("canopyEave") or {}
    keypoints = graph.get("eaveKeypoints") or {}
    return (
        border.get("inferred")
        and not border.get("cornerFit")
        and keypoints.get("applied")
        and not keypoints.get("locked")
        and not graph.get("roofFaces")
    )


def refine(graph, photo, roof, g):
    if not eligible(graph) or not base.active({**graph, "interiorValleys": None}, roof, g):
        return graph
    border = graph["canopyEave"]
    marks = graph["eaveKeypoints"]
    for shape, fit in corners(photo, roof, g):
        pair = continuation(graph, shape, fit, g)
        if pair is None:
            continue
        line, extra = pair
        ring = [list(q) for q in shape.exterior.coords[:-1]]
        spans = [*border.get("inferredSpans", []), *[[fit["point"], q] for q in fit.pop("spans")]]
        fit.update(hip=line["id"], extendedM=extra)
        old = {tuple(m["point"]): m for m in marks.get("corners", [])}
        keys = []
        for i, p in enumerate(ring):
            marker = old.get(tuple(p), dict(point=p, original=p, kind="outside", status="inferred"))
            keys.append({**marker, "vertex": i})
        return {
            **graph,
            "lines": [line if q["id"] == line["id"] else q for q in graph["lines"]],
            "canopyEave": {
                **border,
                "cornerFit": fit,
                "previousRing": border["ring"],
                "ring": ring,
                "inferredSpans": spans,
            },
            "eaveKeypoints": {**marks, "ring": ring, "corners": keys, "inferredSpans": spans},
        }
    return graph
