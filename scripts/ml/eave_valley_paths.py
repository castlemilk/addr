"""Rank missing valley paths from a re-entrant eave to an image-supported upper endpoint."""

import hashlib
from functools import lru_cache

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon

from . import roof_drainage_seams as drainage
from . import valley_return_detector as returns
from .roof_valley_face_cuts import occupied, photo_profile
from .small_roof_elbows import probabilities

VERSION = "eave-valley-paths-v1"
WEIGHTS = drainage.WEIGHTS.with_name(VERSION + ".npz")


@lru_cache(maxsize=1)
def prior_head():
    with np.load(returns.WEIGHTS, allow_pickle=False) as data:
        return dict(data)


def optical_paths(image, roof, g):
    """Continue photographed seams to a nearby outlet or a second visible crease."""
    lo = np.maximum(0, np.floor(np.asarray(roof.bounds[:2]) - 2).astype(int))
    hi = np.minimum(image.size, np.ceil(np.asarray(roof.bounds[2:]) + 2).astype(int))
    if (hi - lo).min() < 5:
        return []
    gray = np.asarray(image.crop((*lo, *hi)).convert("L"))
    found = cv2.createLineSegmentDetector().detect(gray)[0]
    if found is None:
        return []
    sides = np.asarray(found).reshape(-1, 2, 2) + lo
    length = np.linalg.norm(sides[:, 1] - sides[:, 0], axis=1) * g
    keep = [
        i
        for i in np.argsort(-length)
        if length[i] >= 1.25 and roof.covers(Point(sides[i].mean(axis=0)))
    ][:72]
    sides = sides[keep]
    if not len(sides):
        return []
    length = length[keep]
    dirs = (sides[:, 1] - sides[:, 0]) / (length / g)[:, None]
    envelope = roof.buffer(0.0005 / g)
    spans = []
    for i, (a, _) in enumerate(sides):
        u = dirs[i]
        n = u[::-1] * [-1, 1]
        along = (sides - a) @ u * g
        across = np.abs((sides - a) @ n) * g
        collinear = (np.abs(dirs @ u) > 0.985) & (across.max(axis=1) < 0.22)
        touching = (along.min(axis=1) < length[i] + 0.65) & (along.max(axis=1) > -0.65)
        connected = along[collinear & touching]
        if not len(connected):
            continue
        a1 = a + u * min(0, connected.min()) / g
        b1 = a + u * max(length[i], connected.max()) / g
        p = np.array([a1, b1])
        dist = np.array([roof.boundary.distance(Point(v)) * g for v in p])
        if dist[1] < dist[0]:
            p = p[::-1].copy()
            dist = dist[::-1]
            u = -u
        if dist[1] < 0.75 or roof.boundary.distance(Point(p.mean(axis=0))) * g < 0.62:
            continue
        if not envelope.covers(LineString(p)):
            continue
        branch_sides = sides[np.abs(dirs @ u) < 0.84].reshape(-1, 2)
        junction_gap = (
            np.min(np.linalg.norm(branch_sides - p[1], axis=1)) * g if len(branch_sides) else 10
        )
        base_length = np.linalg.norm(p[1] - p[0]) * g
        if base_length < 1.7 or base_length > 22:
            continue
        spans.append((p.copy(), float(junction_gap), int(collinear.sum()), 0))
        ray = LineString([p[0] + u * 0.02 / g, p[0] - u * 2.1 / g])
        crossing = ray.intersection(roof.boundary)
        exits = [
            np.array(v.coords[0])
            for v in getattr(crossing, "geoms", (crossing,))
            if v.geom_type == "Point" and not v.is_empty
        ]
        if exits:
            start = min(exits, key=lambda v: np.linalg.norm(v - p[0]))
            at_outlet = np.array([start, p[1]])
            if np.linalg.norm(start - p[0]) * g > 0.12 and envelope.covers(LineString(at_outlet)):
                spans.append((at_outlet, float(junction_gap), int(collinear.sum()), 1))
    return spans


def propose(image, roof, g, graph, *, views=(), factor=1.0, origin=(0.0, 0.0)):
    """Return proposals in the same coordinate system as the incoming drawing."""
    from shapely.affinity import affine_transform

    offset = np.asarray(origin)
    native = affine_transform(
        roof, [factor, 0, 0, factor, -offset[0] * factor, -offset[1] * factor]
    )
    native_g = g / factor
    chip, translation, step = returns.edge.roof_chip(image, native, native_g)

    def local(r):
        return (np.asarray(r.coords) - translation) / step

    shape = Polygon(local(native.exterior), [local(r) for r in native.interiors])
    options, x = returns.options(chip, shape, native_g * step)
    prior = returns.probabilities_for(x, prior_head())
    p = (
        np.asarray([q["points"] for q in options]).reshape(-1, 2, 2) * step + translation
    ) / factor + offset
    old = [(q["kind"], np.asarray(q["points"]), q.get("score", 0.5)) for q in graph["lines"]]
    nodes = np.asarray([v for kind, points, _ in old if kind != "valley" for v in points]).reshape(
        -1, 2
    )
    envelope = roof.buffer(0.0005 / g)
    result, extra = [], []
    groups = np.asarray([q["anchor"] for q in options])
    for anchor in np.unique(groups):
        indices = np.flatnonzero(groups == anchor)
        kept = []
        for i in indices[np.argsort(-prior[indices], kind="stable")]:
            path = p[i]
            if any(np.linalg.norm(path[1] - q[1]) * g < 0.4 for q in kept):
                continue
            if not envelope.covers(LineString(path)) or occupied(path, old, g):
                continue
            result.append({"points": path.tolist(), "anchor": int(anchor)})
            extra.append([0, prior[i], 0, 0, 0])
            kept.append(path)
            if len(kept) == 6:
                break
    roots = []
    seen = set()
    for native_path, junction, parallels, extended in optical_paths(image, native, native_g):
        path = native_path / factor + offset
        key = tuple(np.rint(path.ravel() * g / 0.20).astype(int))
        if key in seen or occupied(path, old, g):
            continue
        seen.add(key)
        outlet = next(
            (i for i, v in enumerate(roots) if np.linalg.norm(path[0] - v) * g < 1.0), None
        )
        if outlet is None:
            outlet = len(roots)
            roots.append(path[0])
        result.append(dict(points=path.tolist(), anchor=-(outlet + 1)))
        extra.append([1, 0, min(junction, 10), min(parallels, 10), extended])
        if len(seen) >= 55:
            break
    if not result:
        return [], np.empty((0, 0), np.float32)
    paths = np.asarray([q["points"] for q in result])
    corners = np.array([c for c, _, _ in returns.corners(roof, g)]).reshape(-1, 2)
    geometry = []
    for path in paths:
        aa, bb = path
        geometry.append(
            [
                np.linalg.norm(bb - aa) * g,
                roof.boundary.distance(Point(aa)) * g,
                roof.boundary.distance(Point(bb)) * g,
                min(12, np.linalg.norm(corners - aa, axis=1).min() * g) if len(corners) else 12,
                min(12, np.linalg.norm(nodes - bb, axis=1).min() * g) if len(nodes) else 12,
                len(graph["roofFaces"]),
                roof.area * g * g,
            ]
        )
    native_paths = (paths - offset) * factor
    optical = drainage.optical((image, *views), native, native_g, native_paths)
    return result, np.column_stack(
        [extra, geometry, photo_profile(image, native_paths, native_g), optical]
    ).astype(np.float32)


def rank(features, weights):
    if not len(features):
        return np.empty(0)
    return probabilities(features, weights)


def selected(options, scores, threshold, g, *, limit=2):
    indices = []
    anchors = set()
    prior = []
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < threshold:
            break
        q = options[i]
        if q["anchor"] in anchors or occupied(np.asarray(q["points"]), prior, g):
            continue
        indices.append(int(i))
        anchors.add(q["anchor"])
        prior.append(("valley", np.asarray(q["points"]), float(scores[i])))
        if len(indices) == limit:
            break
    return indices


def review_lines(options, scores, indices):
    rows = []
    for i in indices:
        points = options[i]["points"]
        key = hashlib.sha256(np.asarray(points, dtype="<f8").tobytes()).hexdigest()[:12]
        rows.append(
            dict(
                id="eave-path-" + key,
                points=points,
                possibleKind="valley",
                score=round(float(scores[i]), 4),
            )
        )
    return rows
