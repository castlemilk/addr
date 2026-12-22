"""Complete a smaller gable whose two drainage valleys meet on a larger pitched plane."""

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import split

from . import measured_valley_branches as terrain
from .roof_segment_model import face_data


def eave_stop(roof, branch, side, anchor, valleys, g):
    """Where a lower gable enters a roof, project its photographed footprint eave back to the valley."""
    from .roof_gable_profiles import topology

    p = np.asarray(branch["points"])[:: 1 if side == 0 else -1]
    other = np.asarray(anchor["points"], dtype=float)
    start = int(np.linalg.norm(other - p[0], axis=1).argmax())
    stem = other[start]
    v = other[1 - start] - stem
    v /= np.linalg.norm(v)
    travel = (p[1] - p[0]) * g
    length = np.linalg.norm(travel)
    u = travel / length
    rim = roof.simplify(0.12 / g, preserve_topology=True)
    choices = []
    for end, angle, partner in topology(valleys, anchor, g):
        if end != start or not 48 <= angle <= 132:
            continue
        b = np.asarray(partner["points"])
        leg = b[np.linalg.norm(b - stem, axis=1).argmax()] - stem
        axis = v + leg / np.linalg.norm(leg)
        axis /= np.linalg.norm(axis)
        for ring in (rim.exterior, *rim.interiors):
            coords = np.array(ring.coords)
            for a, b in zip(coords[:-1], coords[1:], strict=True):
                edge = (b - a) * g
                le = np.linalg.norm(edge)
                if le < 1.6 or abs(axis @ edge) / le < 0.976:
                    continue
                mat = np.column_stack([u, -edge / le])
                if abs(np.linalg.det(mat)) < 0.30:
                    continue
                pos, on = np.linalg.solve(mat, (a - p[0]) * g)
                miss = max(0.0, -on, on - le)
                if 1.15 <= pos < length - 0.3 and miss <= min(2.25, 0.33 * le):
                    choices.append((miss, -le, pos))
    return float(min(choices)[2]) if choices else None


def ridge_ray(profile, roof, joint, arms):
    """Search near the valley angle bisector for an actual measured convex crest to the eave."""
    if profile.height is None:
        return None
    directions = []
    for q in arms:
        p = np.asarray(q["points"])
        d = p[np.linalg.norm(p - joint, axis=1).argmax()] - joint
        directions.append(d / np.linalg.norm(d))
    bisector = np.sum(directions, axis=0)
    axis = bisector / max(np.linalg.norm(bisector), 1e-8)
    cross = axis[::-1] * [-1, 1]
    reach = np.linalg.norm(np.subtract(roof.bounds[2:], roof.bounds[:2])) + 1
    best = None
    for angle in np.deg2rad(np.arange(-15, 15.1, 1.5)):
        u = axis * np.cos(angle) + cross * np.sin(angle)
        ray = LineString([joint, joint + u * reach])
        active = roof.intersection(ray)
        parts = [active] if active.geom_type == "LineString" else getattr(active, "geoms", [])
        pieces = [
            p
            for p in parts
            if p.geom_type == "LineString" and p.distance(Point(joint)) * profile.g < 0.015
        ]
        if not pieces:
            continue
        length = max(p.length for p in pieces) * profile.g
        if not 2.4 < length < 35:
            continue
        n = u[::-1] * [-1, 1]
        t = np.linspace(0.75, length - 0.75, max(5, int(length / 0.25)))
        grid = ((joint - profile.ref) * profile.g + t[:, None] * u) / profile.cell
        h = terrain.sample(profile.height, grid)
        drops = [(h - terrain.sample(profile.height, grid + s * n / profile.cell)) for s in (-1, 1)]
        fall = np.minimum(*drops)
        longitudinal = np.abs(np.diff(h) / (t[1] - t[0]))
        share = float((fall > 0.09).mean())
        if share < 0.70 or np.median(longitudinal) > 0.26 or np.quantile(fall, 0.6) < 0.19:
            continue
        score = float(np.mean(np.clip(fall, -0.5, 0.75)) - 0.3 * np.median(longitudinal))
        if best is None or score > best[0]:
            best = (score, joint + u * length / profile.g, share)
    return best


def install(graph, joint, end, g, tag):
    """Dissolve only faces crossed by the verified crest. All older classified folds must survive."""
    path = LineString([joint, end])
    shapes = {f["id"]: Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]}
    touched = {k for k, s in shapes.items() if s.intersection(path).length * g > 0.045}
    if not touched:
        return None
    if any(set(q.get("faces", [])) <= touched for q in graph["lines"]):
        return None
    merged = shapely.union_all([shapes[k] for k in sorted(touched)], grid_size=1e-6)
    if merged.geom_type != "Polygon" or any(
        merged.boundary.distance(Point(p)) * g > 0.026 for p in (joint, end)
    ):
        return None
    unit = (end - joint) / np.linalg.norm(end - joint)
    parts = list(split(merged, LineString([joint - unit * 0.06 / g, end + unit * 0.06 / g])).geoms)
    if len(parts) != 2 or min(p.area for p in parts) * g * g < 1.1:
        return None
    new_ids = [f"{tag}-face-{j + 1}" for j in range(2)]
    margins = [s.boundary.buffer(0.024 / g) for s in parts]
    if any(path.intersection(m).length < 0.991 * path.length for m in margins):
        return None

    def redirect(q):
        if not set(q.get("faces", [])) & touched:
            return q
        line = LineString(q["points"])
        if line.length <= 0:
            return None
        owners = [
            i for i, b in enumerate(margins) if line.intersection(b).length >= 0.991 * line.length
        ]
        if len(owners) != 1 or len(set(q["faces"]) & touched) != 1:
            return None
        return {**q, "faces": [new_ids[owners[0]] if f in touched else f for f in q["faces"]]}

    lines = [redirect(q) for q in graph["lines"]]
    if any(q is None for q in lines):
        return None
    seams = [s for q in graph.get("visibleSeams", []) if (s := redirect(q)) is not None]
    faces = [q for q in graph["roofFaces"] if q["id"] not in touched]
    for i, s in enumerate(parts):
        faces.append({**face_data(s, i, g), "id": new_ids[i]})
    crest = dict(
        id=tag,
        kind="ridge",
        faces=new_ids,
        points=np.array([joint, end]).round(6).tolist(),
        source="measured cross-gable crest",
    )
    return {**graph, "lines": [*lines, crest], "roofFaces": faces, "visibleSeams": seams}


def measured_junction(profile, joint, end, arms):
    """Intersect the large roof plane with both sides of the smaller gable."""
    from itertools import product

    cell, g = profile.cell, profile.g
    patches = terrain.planes(profile.height, profile.mask, cell)
    if len(patches) < 3:
        return None
    planes = np.asarray([p for p, _, _ in patches])
    root = (joint - profile.ref) * g
    ridge = (end - joint) / np.linalg.norm(end - joint)
    wings, backs, dirs = [], [], []
    for q in arms:
        p = np.asarray(q["points"])
        vector = p[np.linalg.norm(p - joint, axis=1).argmax()] - joint
        size = np.linalg.norm(vector) * g
        if size < 2.15:
            return None
        u = vector * g / size
        n = u[::-1] * [-1, 1]
        n *= 1 if n @ ridge > 0 else -1
        station = np.linspace(1.6, min(4.4, size - 0.25), 7)
        pts = root + station[:, None] * u
        wings.append(np.vstack([pts + d * n for d in (0.9, 1.35)]))
        backs.append(np.vstack([pts - d * n for d in (0.9, 1.35)]))
        dirs.append(u)
    groups = [np.vstack(backs), *wings]
    error = []
    for xy in groups:
        z = terrain.sample(profile.height, xy / cell)
        error.append(np.median(abs(xy @ planes[:, :2].T + planes[:, 2] - z[:, None]), axis=0))
    result = None
    for a, b, c in product(*[np.argsort(ds)[:3] for ds in error]):
        if len({a, b, c}) != 3:
            continue
        host, up, down = planes[[a, b, c]]
        delta = np.stack([up - host, down - host])
        if abs(np.linalg.det(delta[:, :2])) < 0.07:
            continue
        new = np.linalg.solve(delta[:, :2], -delta[:, 2])
        shift = np.linalg.norm(new - root)
        if shift > 1.55:
            continue
        axes = [(f[:2] / np.linalg.norm(f[:2]))[::-1] * [-1, 1] for f in delta]
        angles = [abs(u @ v) for u, v in zip(axes, dirs, strict=True)]
        if min(angles) < 0.961:
            continue
        residual = float(sum(ds[j] for ds, j in zip(error, (a, b, c), strict=True)) / 3)
        if residual > 0.31:
            continue
        cost = residual + 0.035 * shift + 0.6 * (2 - sum(angles))
        if result is None or cost < result[0]:
            result = cost, new / g + profile.ref
    return None if result is None else result[1]


def move_join(graph, roof, joint, new, g):
    if roof.boundary.distance(Point(joint)) * g < 0.15 or not roof.contains(Point(new)):
        return None

    def vertices(points):
        a = np.asarray(points, float).copy()
        a[np.linalg.norm(a - joint, axis=1) * g < 0.003] = new
        return a.round(6).tolist()

    updates = []
    shapes = {}
    for face in graph["roofFaces"]:
        ring = vertices(face["ring"])
        holes = [vertices(h) for h in face["holes"]]
        if "surfaceTriangles" in face and (ring != face["ring"] or holes != face["holes"]):
            return None
        shape = Polygon(ring, holes)
        if not shape.is_valid or shape.area * g * g < 0.0001:
            return None
        shapes[face["id"]] = shape
        updates.append(
            {**face, "ring": ring, "holes": holes, "areaM2": round(shape.area * g * g, 3)}
        )
    union = shapely.union_all(list(shapes.values()))
    if (
        union.symmetric_difference(roof).area + sum(s.area for s in shapes.values()) - union.area
    ) * g * g > 0.006:
        return None
    result = {**graph, "roofFaces": updates}
    for key in ("lines", "visibleSeams"):
        rows = []
        for q in graph.get(key, []):
            coords = vertices(q["points"])
            line = LineString(coords)
            if any(
                line.intersection(shapes[i].boundary.buffer(0.024 / g)).length < 0.991 * line.length
                for i in q["faces"]
            ):
                return None
            rows.append({**q, "points": coords})
        result[key] = rows
    result["apexes"] = [{**a, "point": vertices([a["point"]])[0]} for a in graph["apexes"]]
    return result


def terminate_arms(graph, arms, root, profile):
    from .roof_gable_profiles import certified_run, topology

    new_lines = []
    for q in graph["lines"]:
        if q["id"] not in arms:
            new_lines.append(q)
            continue
        p = np.asarray(q["points"])
        source = int(np.linalg.norm(p - root, axis=1).argmin())
        if any(
            end != source and angle > 153 and s["kind"] == "valley"
            for end, angle, s in topology(graph, q, profile.g)
        ):
            new_lines.append(q)
            continue
        p = p[:: 1 if source == 0 else -1]
        xy, d = profile.stations(p)
        _, _, rise = profile.features(xy, d)
        length = np.linalg.norm(p[1] - p[0]) * profile.g
        run = certified_run(np.ones(len(xy)), rise, length, 0.5)
        if (
            run is not None
            and run[0] < 1.35
            and run[1] > max(1.6, 0.40 * length)
            and length - run[1] > 0.85
            and np.median(rise[-max(2, round(0.65 * len(xy) / length)) :]) < -0.06
        ):
            q = {
                **q,
                "points": np.array([p[0], p[0] + (p[1] - p[0]) * run[1] / length])
                .round(6)
                .tolist(),
            }
        new_lines.append(q)
    return {**graph, "lines": new_lines}


def complete(graph, roof, profile, forks):
    if profile.height is None or not forks:
        return graph, []
    patches = []
    for i, node in enumerate(forks):
        lines = {q["id"]: q for q in graph["lines"]}
        joint = np.asarray(node["point"])
        arms = [lines[k] for k in node["arms"]]
        hypothesis = ridge_ray(profile, roof, joint, arms)
        if hypothesis is None:
            continue
        score, end, share = hypothesis
        p = LineString([joint, end])
        if any(
            p.intersection(LineString(q["points"]).buffer(0.4 / profile.g, cap_style="flat")).length
            > 0.45 * p.length
            for q in graph["lines"]
        ):
            continue
        refined = measured_junction(profile, joint, end, arms)
        candidate = graph
        if refined is not None:
            adjusted = move_join(graph, roof, joint, refined, profile.g)
            if adjusted is not None:
                updated = {q["id"]: q for q in adjusted["lines"]}
                ray = ridge_ray(profile, roof, refined, [updated[q["id"]] for q in arms])
                if ray is not None:
                    score, end, share = ray
                    joint = refined
                    candidate = terminate_arms(adjusted, set(node["arms"]), joint, profile)
        tag = f"cross-gable-ridge-{i + 1}"
        installed = install(candidate, joint, end, profile.g, tag)
        if installed is not None:
            graph = installed
            patches.append(
                dict(
                    ridge=tag,
                    arms=node["arms"],
                    junction=joint.round(6).tolist(),
                    measuredSpanM=round(float(np.linalg.norm(end - joint) * profile.g), 3),
                    bothSidesFall=round(share, 3),
                    meanSupport=round(score, 3),
                )
            )
    return graph, patches
