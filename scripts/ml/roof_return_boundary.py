"""Square off a clipped projecting wing using photographed fascia and its two valley outlets."""

from itertools import combinations

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon

from .intersecting_pitch_evidence import units
from .roof_terrace_evidence import RoofImage


def fascia(photo, frame, wall, guess, low, high, g):
    """Use observed line segments in the return's span. Tree edges cannot define the offset."""
    rgb = np.asarray(photo.convert("RGB"))
    segments = cv2.createLineSegmentDetector().detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))[0]
    if segments is None:
        return None
    p = segments.reshape(-1, 2, 2) @ frame
    centre = p[:, :, 0].mean(1)
    overlap = np.minimum(high, p[:, :, 1].max(1)) - np.maximum(low, p[:, :, 1].min(1))
    use = (
        (abs(centre - guess) * g < 0.42)
        & ((wall - centre) * g > 0.35)
        & (overlap * g > 0.76)
        & (abs(units(p[:, 1] - p[:, 0])[:, 1]) > 0.995)
    )
    if not use.any():
        return None
    t = np.linspace(low, high, 101)
    covered = (
        ((t >= p[use, :, 1].min(1)[:, None]) & (t <= p[use, :, 1].max(1)[:, None])).any(0).mean()
    )
    if covered < 0.4:
        return None
    return np.average(centre[use], weights=overlap[use]), float(covered)


def fit(photo, polygon, g, axis, apex, head, tips):
    ring = np.array(polygon.exterior.coords[:-1])
    if len(ring) < 6:
        return None
    # Rotate into the roof's own axes, then enumerate both traversals of the eave.
    delta = head - tips.mean(0)
    angles = axis + np.arange(4) * np.pi / 2
    dirs = np.column_stack((np.cos(angles), np.sin(angles)))
    u = dirs[(dirs @ delta).argmax()]
    if units(delta) @ u < 0.976:
        return None
    v = u[::-1] * [-1, 1]
    if (apex - head) @ v < 0:
        v = -v
    frame = np.stack([u, v], axis=1)
    tips = tips @ frame
    order = np.argsort(tips[:, 1])
    tips = tips[order]
    if abs(tips[0, 0] - tips[1, 0]) * g > 0.48:
        return None
    # Run from the exposed upper corner, across the old taper, to the inferred corner.
    idx = np.linalg.norm(ring - apex, axis=1).argmin()
    if np.linalg.norm(ring[idx] - apex) * g > 0.03:
        return None
    for step in (1, -1):
        q = ring[(idx + (np.arange(len(ring)) - 3) * step) % len(ring)] @ frame
        top, inside, bevel, hidden, foot = q[:5]
        wall = np.median([*tips[:, 0], hidden[0]])
        if (
            np.ptp([top[0], inside[0], wall, hidden[0]]) * g > 0.75
            or abs(hidden[1] - foot[1]) * g > 0.62
            or (foot[0] - wall) * g < 2.5
            or not 0.4 < (wall - bevel[0]) * g < 2.8
            or (bevel[1] - inside[1]) * g < 0.6
            or abs(top[1] - q[-1, 1]) * g > 0.8
        ):
            continue
        h = head @ frame
        d = tips - h
        if (d[:, 0] * g > -0.8).any() or (np.abs(np.abs(d[:, 1] / d[:, 0]) - 1) > 0.32).any():
            continue
        low, high = h[1] + (wall - h[0]) * d[:, 1] / d[:, 0]
        if not (
            low < bevel[1] < high
            and (low - top[1]) * g > 1
            and (foot[1] - high) * g > 1
            and (high - low) * g > 2
            and abs(low - inside[1]) * g < 1.7
        ):
            continue
        hit = fascia(photo, frame, wall, bevel[0], low, high, g)
        if hit is None:
            continue
        front, support = hit
        # Intersect straight runs. Never pull a corner to the nearest foliage pixel.
        box = np.array(
            [
                [wall, top[1]],
                [wall, low],
                [front, low],
                [front, high],
                [wall, high],
                [wall, foot[1]],
            ]
        )
        pts = (np.vstack([box, q[4:]]) @ frame.T).round(6)
        if step < 0:
            pts = pts[::-1]
        new = Polygon(pts, polygon.interiors)
        if (
            not new.is_valid
            or new.symmetric_difference(polygon).area > 0.08 * polygon.area
            or np.any(pts < 0)
            or np.any(pts >= photo.size)
        ):
            continue
        box = (box @ frame.T).round(6)
        return dict(
            ring=pts.tolist(),
            apex=box[5].tolist(),
            outlets=box[[1, 4]][np.argsort(order)],
            corners=box[1:5].tolist(),
            projectionM=round((wall - front) * g, 3),
            widthM=round((high - low) * g, 3),
            support=round(support, 3),
            axes=np.stack([-v, u]),
        )


def refine(graph, photo, polygon, g):
    border = graph.get("canopyEave")
    from .roof_interior_valleys import active

    if (
        not border
        or not border.get("inferred")
        or border.get("returnFit")
        or not graph.get("eaveKeypoints", {}).get("applied")
        or not border.get("inferredSpans")
        or graph.get("roofFaces")
        or not active(graph, polygon, g)
    ):
        return graph
    predicted = {q["id"] for q in graph.get("valleyForks", {}).get("added", [])}
    eligible = [
        q
        for q in graph["lines"]
        if q["id"] in predicted
        and q["kind"] == "valley"
        and q.get("source") == "paired valley on the aerial"
    ]
    if len(eligible) < 2:
        return graph
    theta = RoofImage(photo, polygon, g).axis
    for a, b in combinations(eligible, 2):
        if a["points"][0] != b["points"][0]:
            continue
        head = np.asarray(a["points"][0])
        tips = np.array([a["points"][1], b["points"][1]])
        change = fit(photo, polygon, g, theta, np.array(border["apex"]), head, tips)
        if change is None:
            continue
        ends = change.pop("outlets")
        axes = change.pop("axes")
        updated = {q["id"]: end.tolist() for q, end in zip([a, b], ends, strict=True)}
        lines = [
            {**q, "points": [q["points"][0], updated[q["id"]]]} if q["id"] in updated else q
            for q in graph["lines"]
        ]
        roof = Polygon(change["ring"], border.get("holes", []))
        if not all(roof.buffer(0.0005 / g).covers(LineString(q["points"])) for q in lines):
            continue
        apex = change.pop("apex")
        spans = []
        for u in axes:
            n = max((np.asarray(line[-1]) - apex) @ u for line in border["inferredSpans"])
            spans.append([apex, (apex + n * u).round(6).tolist()])
        new = {
            **border,
            "apex": apex,
            "inferredSpans": spans,
            "ring": change.pop("ring"),
            "previousRing": border["ring"],
            "returnFit": change,
        }
        forks = graph["valleyForks"]
        links = {q["id"]: q["points"] for q in lines}
        forks = {
            **forks,
            "added": [{**q, "points": links[q["id"]]} for q in forks["added"]],
            "outletReview": [q for q in forks.get("outletReview", []) if q["id"] not in updated],
        }
        ring = new["ring"]
        markers = []
        previous = {tuple(m["point"]): m for m in graph["eaveKeypoints"].get("corners", [])}
        for i, p in enumerate(ring):
            if tuple(p) in previous and p != apex and p not in change["corners"]:
                markers.append({**previous[tuple(p)], "vertex": i})
                continue
            near = np.array([ring[i - 1], ring[(i + 1) % len(ring)]])
            mid = np.asarray(p) + units((near - p).sum(0)) * 0.05
            markers.append(
                dict(
                    vertex=i,
                    point=p,
                    original=p,
                    kind="outside" if roof.covers(Point(mid)) else "inside",
                    status="inferred" if p == apex or p in change["corners"] else "uncertain",
                )
            )
        marks = {**graph["eaveKeypoints"], "ring": ring, "corners": markers, "inferredSpans": spans}
        return {
            **graph,
            "lines": lines,
            "canopyEave": new,
            "valleyForks": forks,
            "eaveKeypoints": marks,
        }
    return graph
