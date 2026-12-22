"""Check a valley from a re-entrant eave against the folds meeting its uphill end."""

import numpy as np
from shapely.geometry import LineString, Point

from .connected_pitch_geometry import dissolve_duplicate_faces

VERSION = "aerial-valley-contacts-v1"


def alternatives(roof, g, lines, valley):
    """An eave can continue up a roof step instead of draining diagonally to a fork."""
    ring = np.asarray(roof.exterior.coords[:-1])
    points = np.asarray(valley["points"])
    if len(points) != 2 or np.linalg.norm(points[1] - points[0]) * g < 2:
        return
    distances = np.linalg.norm(points[:, None] - ring, axis=2)
    end, corner = np.unravel_index(distances.argmin(), distances.shape)
    outlet, junction = points[end], points[1 - end]
    if distances[end, corner] * g > 0.12 or roof.boundary.distance(Point(junction)) * g < 0.55:
        return
    sides = ring[corner] - ring[[(corner - 1) % len(ring), (corner + 1) % len(ring)]]
    lengths = np.linalg.norm(sides, axis=1)
    if min(lengths) * g < 0.65:
        return
    sides /= lengths[:, None]
    turn = sides[0, 0] * sides[1, 1] - sides[0, 1] * sides[1, 0]
    if turn * (1 if roof.exterior.is_ccw else -1) < 0.55:
        return
    arms = []
    for line in lines:
        if line["kind"] not in ("ridge", "hip") or len(line["points"]) != 2:
            continue
        coords = np.asarray(line["points"])
        d = np.linalg.norm(coords - junction, axis=1)
        if d.min() * g <= 0.12 and d.max() * g >= 0.65:
            arms.append((line, coords[d.argmax()] - junction))
    axes = [v / np.linalg.norm(v) for _, v in arms]
    if not any(abs(a @ b) < 0.94 for i, a in enumerate(axes) for b in axes[i + 1 :]):
        return
    old = LineString([outlet, junction])
    for ridge, _ in arms:
        if ridge["kind"] != "ridge":
            continue
        crest = LineString(ridge["points"])
        for direction in sides:
            ray = LineString([outlet, outlet + direction * (old.length + crest.length)])
            hit = ray.intersection(crest)
            if hit.geom_type != "Point" or hit.is_empty:
                continue
            along = crest.project(hit)
            if min(along, crest.length - along) * g < 0.55:
                continue
            side = LineString([outlet, hit.coords[0]])
            if side.length * g < 1.65 or not roof.buffer(0.001 / g).covers(side):
                continue
            interior = LineString([side.interpolate(0.05 / g), side.interpolate(-0.05 / g)])
            if any(
                interior.intersects(LineString(q["points"]))
                for q in lines
                if q["id"] not in (valley["id"], ridge["id"])
            ):
                continue
            yield np.array(old.coords), np.array(side.coords), ridge["id"]


def image_check(view, paths):
    """Compare the two competing directions, including the approach to the proposed fork."""
    local = (paths - view.origin) * view.scale
    rgb = view.sample(view.rgb, local, [-0.35, -0.17, 0, 0.17, 0.35], count=23)
    r, green, b = np.moveaxis(rgb, -1, 0)
    canopy = (green > r * 1.12) & (green > b * 1.12)
    gray = 0.299 * r + 0.587 * green + 0.114 * b
    clear = (gray > 38) & (gray < 242) & ~canopy
    if min(clear[:, 3:-2].mean(axis=(1, 2))) < 0.88:
        return None
    contrast = np.ptp(gray, axis=2)
    proposed, side = contrast
    # A genuine crease can be dark, bright or a change in tone. Protect any of the
    # three, including a line that is only clear as it approaches the interior fork.
    weak = np.quantile(proposed[3:-3], 0.75)
    near_fork = np.median(proposed[14:20])
    side_signal = np.quantile(side[2:17], 0.25)
    if weak > 13 or near_fork > 13 or side_signal < max(18, 2.5 * weak):
        return None
    # Report only the portion visible continuously from the eave. The calculated
    # intersection with the ridge is a search limit, not a measured upper endpoint.
    seen = side >= 16
    stops = np.flatnonzero(~seen[1:-1] & ~seen[2:]) + 1
    end = int(stops[0] - 1) if len(stops) else len(seen) - 1
    fraction = 0.06 + 0.88 * end / (len(seen) - 1)
    if fraction < 0.52:
        return None
    return dict(
        branchContrast=round(float(weak), 1),
        nearForkContrast=round(float(near_fork), 1),
        sideContrast=round(float(side_signal), 1),
        visibleFraction=round(fraction, 3),
    )


def revise(graph, views, roof, g):
    lines = graph.get("lines", [])
    valleys = [
        q
        for q in lines
        if q["kind"] == "valley"
        and not (
            q.get("reviewOnly")
            or q.get("inferredUnderCanopy")
            or q.get("source") in ("human", "reviewer")
        )
    ]
    if (
        not valleys
        or not views
        or graph.get("heightSource")
        or graph.get("source") not in (None, "aerial")
        or graph.get("terraceModel", {}).get("heightSource")
        or roof.geom_type != "Polygon"
    ):
        return graph
    previous = graph.get("valleyContactCheck", {}).get("checks", [])
    retained = [c for c in previous if c["decision"] == "withheld"]
    checks = []
    for valley in valleys:
        for old, side, ridge in alternatives(roof, g, lines, valley):
            evidence = [image_check(view, np.stack((old, side))) for view in views]
            if not all(evidence):
                continue
            stop = side[0] + min(e["visibleFraction"] for e in evidence) * (side[1] - side[0])
            checks.append(
                dict(
                    lineId=valley["id"],
                    junction=old[1].tolist(),
                    ridgeId=ridge,
                    observedSide=[side[0].tolist(), stop.round(6).tolist()],
                    observations=evidence,
                )
            )
            break
    if not checks:
        if previous and retained != previous:
            graph = {k: v for k, v in graph.items() if k != "valleyContactCheck"}
            if retained:
                graph["valleyContactCheck"] = dict(version=VERSION, checks=retained)
        return graph
    # A single capture can flag a conflict. Withdrawal requires independent views.
    drop = {c["lineId"] for c in checks} if len(views) >= 2 else set()
    result = graph
    if drop:
        if graph.get("faceAudit", {}).get("status") == "segmented" or any(
            q.get("faces") or q.get("faceSpans") for q in valleys if q["id"] in drop
        ):
            merged = dissolve_duplicate_faces(graph, drop, roof, g)
            cover_ids = {a["id"] for a in graph.get("roofAttachments", [])}
            if merged is None or any(
                f not in merged["roofFaces"] for f in graph["roofFaces"] if f["id"] in cover_ids
            ):
                drop.clear()
            else:
                result = merged
        else:
            result = {**graph, "lines": [q for q in lines if q["id"] not in drop]}
    for c in checks:
        c["decision"] = "withheld" if c["lineId"] in drop else "review"
    seams = [
        dict(
            id=c["lineId"] + "-side",
            points=c["observedSide"],
            kind="unclassified",
            reviewReason="Visible continuation of the eave. Check for a roof-level change.",
        )
        for c in checks
        if c["lineId"] in drop
    ]
    revised = {
        **result,
        "visibleSeams": [*result.get("visibleSeams", []), *seams],
        "valleyContactCheck": {"version": VERSION, "checks": retained + checks},
    }
    if seams and "faceAudit" in result:
        audit = result["faceAudit"]
        revised["faceAudit"] = {
            **audit,
            "uncertainBoundaries": audit.get("uncertainBoundaries", 0) + len(seams),
        }
    return revised
