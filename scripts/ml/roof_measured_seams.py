"""Insert a measured plane intersection only where it can divide an existing face coherently."""

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from . import measured_valley_branches as terrain
from . import roof_valley_face_cuts as cuts


def proposals(profile, roof, graph):
    if profile.height is None:
        return []
    _, weights = terrain.registered()
    candidates, x = terrain.features(
        profile.height, roof, profile.g, profile.ref, profile.cell, graph
    )
    scores = terrain.probabilities(x, weights)
    return [
        (np.asarray(candidates[i]["points"]), float(scores[i]))
        for i in np.argsort(-scores, kind="stable")
    ]


def install(graph, roof, p, g, confidence):
    if cuts.occupied(p, [(q["kind"], np.asarray(q["points"]), 0) for q in graph["lines"]], g):
        return None
    segment = LineString(p)
    u = (p[1] - p[0]) / segment.length
    reach = np.linalg.norm(np.subtract(roof.bounds[2:], roof.bounds[:2])) + 1
    ray = LineString([p.mean(0) - u * reach, p.mean(0) + u * reach])
    names = {face["id"] for face in graph["roofFaces"]}
    for f in graph["roofFaces"]:
        if f["id"] + "-valley-1" in names:
            continue
        poly = Polygon(f["ring"], f["holes"])
        if not poly.covers(Point(p.mean(0))):
            continue
        full = poly.intersection(ray)
        for chord in [full] if full.geom_type == "LineString" else getattr(full, "geoms", []):
            if chord.geom_type != "LineString" or not chord.length:
                continue
            endpoints = np.asarray(chord.coords)[[0, -1]]
            d = (endpoints - p[0]) @ u
            a, b = max(0, d.min()), min(segment.length, d.max())
            if b - a < max(1.2 / g, 0.90 * segment.length):
                continue
            # The crease ends where there are two observed support planes. The longer
            # chord is solely a geometric partition and is never presented as a roof line.
            actual = np.stack([p[0] + u * a, p[0] + u * b])
            result = cuts.face_split(
                graph, dict(owner=f["id"], points=endpoints.tolist()), g, confidence
            )
            if result is None:
                continue
            existing = {q["id"] for q in graph["lines"]}
            new = result["lines"][-1]
            suffix = 1
            name = f"measured-valley-{suffix}"
            while name in existing:
                suffix += 1
                name = f"measured-valley-{suffix}"
            result["lines"][-1] = {
                **new,
                "id": name,
                "source": "measured pitched faces",
                "points": actual.round(6).tolist(),
            }
            return result
    return None


def apply(graph, roof, profile, threshold, limit):
    if profile.height is None or threshold > 1:
        return graph
    for p, score in proposals(profile, roof, graph):
        if score < threshold or limit <= 0:
            break
        trial = install(graph, roof, p, profile.g, score)
        if trial is not None:
            graph = trial
            limit -= 1
    return graph
