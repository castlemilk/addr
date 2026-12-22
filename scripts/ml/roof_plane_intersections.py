"""Find a pair of plane intersections sharing the ridge of a projecting wing.

All paths are in the original local metric frame. The photo offset is used
only for sampling and reversible projection onto the original photograph.
"""

import json
from functools import cache
from hashlib import sha256

import cv2
import numpy as np
from shapely import covers, linestrings
from shapely.affinity import scale
from shapely.geometry import LineString, Point, Polygon

from . import roof_plane_registration as registration
from . import roof_valley_stops as parent
from .intersecting_pitch_evidence import corners, cross, units

VERSION = "plane-intersections-v1"
MODEL = parent.MODEL.with_name(VERSION)
base = parent.base
norm = np.linalg.norm
EMPTY = np.empty((0, 3, 2))


def frame(roof):
    ring = np.asarray(roof.exterior.coords)
    e = np.diff(ring, axis=0)
    length = norm(e, axis=1)
    angle = np.arctan2(e[:, 1], e[:, 0])
    axis = np.angle((length * np.exp(4j * angle)).sum()) / 4
    u = np.array([np.cos(axis), np.sin(axis)])
    return np.array([u, u[::-1] * [-1, 1], -u, u[::-1] * [1, -1]])


def image_segments(rgb, delta, g):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(5, 5)).apply(gray)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    raw = lsd.detect(gray)[0]
    if raw is None:
        return np.empty((0, 2, 2))
    p = (raw.reshape(-1, 2, 2) - delta) * g
    size = norm(p[:, 0] - p[:, 1], axis=1)
    return p[np.argsort(-size, kind="stable")[:100]][np.sort(size)[::-1][:100] > 0.92]


def wing(tip, side):
    # Three planes in local coordinates at the apex. Main -y, left +kx,
    # right -kx. Away from the apex y=k|x| is the common height.
    a, b = side[:, 0], side[:, 1]
    across = units(b - a)
    middle = (a + b) / 2
    foot = a + np.sum((tip - a) * across, axis=1)[:, None] * across
    run = norm(tip - foot, axis=1)
    half = norm(b - a, axis=1) / 2
    ratio = run / np.maximum(0.01, half)
    valid = (
        (ratio > 0.53)
        & (ratio < 1.74)
        & (run > 1.0)
        & (run < 9.6)
        & (half > 1.05)
        & (half < 9.4)
        & (norm(foot - middle, axis=1) < 0.45 * half)
    )
    return np.stack([tip, a, b], axis=1)[valid]


def plane_sets(shape, segments, geo):
    """Generate a common meeting of the main pitch and a cross gable.
    Include inset wings whose step does not affect the exterior outline."""
    pts, axis, inside, _ = geo
    axes = frame(shape)
    chunks = []
    p = pts[inside]
    if len(p) >= 2:
        i, j = np.triu_indices(len(p), 1)
        a, b = p[i], p[j]
        mid = (a + b) / 2
        tangent = (b - a) / 2
        up = tangent[:, ::-1] * [-1, 1]
        bis = axis[inside]
        sign = np.sign(((bis[i] + bis[j]) * up).sum(1))
        for factor in [1.0, 0.8, 1.25]:
            v = mid + up * sign[:, None] * factor
            valid = ((units(v - a) * bis[i]).sum(1) > 0.89) & (
                (units(v - b) * bis[j]).sum(1) > 0.89
            )
            chunks.append(wing(v[valid], np.stack([a, b], axis=1)[valid]))
    if len(segments):
        edge = segments[:, 1] - segments[:, 0]
        length = norm(edge, axis=1)
        unit = units(edge)
        diagonal = np.max(abs(unit @ axes.T), axis=1)
        steps = np.where((diagonal < 0.884) & (length > 1.0))[0]
        # Meet two projected diagonal traces at their common crease.
        if len(steps) > 1:
            i, j = np.triu_indices(len(steps), 1)
            i, j = steps[i], steps[j]
            keep = abs((unit[i] * unit[j]).sum(1)) < 0.46
            i, j = i[keep], j[keep]
            t = cross(segments[j, 0] - segments[i, 0], unit[j]) / cross(unit[i], unit[j])
            tip = segments[i, 0] + t[:, None] * unit[i]
            pair = segments[np.column_stack([i, j])]
            ds = norm(pair - tip[:, None, None], axis=3)
            good = (ds.min(2).max(1) < 1.25) & (ds.max(2).min(1) > 1.25)
            far = pair[np.arange(len(i))[:, None], np.arange(2), ds.argmax(2)]
            chunks.append(wing(tip[good], far[good]))
        # A single measured side can supply the second pitch. Evaluate
        # both possible directions before deciding which side is uphill.
        if len(steps):
            tip, outer = segments[steps].transpose(1, 0, 2)
            t = np.vstack([tip, outer])
            a = np.vstack([outer, tip])
            for scale_ in (1.0, 1.28):
                d = (a - t) * scale_
                for sign in (-1, 1):
                    b = t + sign * d[:, ::-1] * [-1, 1]
                    chunks.append(wing(t, np.stack([t + d, b], axis=1)))
        # An observed crest gives the direction of rise and an estimate
        # of the head. Inset or shadowed folds can lack either arm.
        straight = np.flatnonzero((diagonal > 0.985) & (length > 1.25))[:26]
        if len(straight):
            a, b = segments[straight].transpose(1, 0, 2)
            t = np.vstack([a, b])
            d = np.vstack([b - a, a - b])
            normal = axes[(units(d) @ axes.T).argmax(1)]
            tangent = normal[:, ::-1] * [-1, 1]
            for depth in [norm(d, axis=1), 1.55, 2.2, 3.0, 3.9, 5.1, 6.3]:
                k = np.broadcast_to(depth, (len(t),))[:, None]
                chunks.append(
                    wing(
                        t,
                        np.stack([t + (normal - tangent) * k, t + (normal + tangent) * k], axis=1),
                    )
                )
    if not chunks:
        return EMPTY
    p = np.concatenate(chunks)
    if not len(p):
        return EMPTY
    # Consistent handedness, so each side has an inside and outside.
    swap = cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) < 0
    p[swap] = p[swap][:, [0, 2, 1]]
    _, index = np.unique(np.round(p.reshape(-1, 6) / 0.22), axis=0, return_index=True)
    p = p[np.sort(index)]
    line = linestrings(p[:, [1, 0, 2]])
    return p[covers(shape.buffer(0.07), line)]


def samples(rgb, points, g, delta):
    xy = (points / g + delta).astype("f4")
    return (
        cv2.remap(
            rgb,
            xy.reshape(len(points), -1, 2),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        .reshape(*points.shape[:-1], 3)
        .astype("f4")
    )


def statistics(rgb, lines, g, offset):
    a, b = lines[:, 0], lines[:, 1]
    u = units(b - a)
    normal = u[:, ::-1] * [-1, 1]
    along = np.linspace(0.06, 0.94, 15)
    centre = a[:, None] + along[None, :, None] * (b - a)[:, None]
    positions = np.array([-0.53, -0.22, 0, 0.22, 0.53])
    data = samples(
        rgb,
        centre[:, :, None, :] + normal[:, None, None, :] * positions[None, None, :, None],
        g,
        offset,
    )
    l0, left_side, m, r, r0 = data.transpose(2, 0, 1, 3)
    edge = r - left_side
    contrast = abs(edge).mean(2)
    colour = edge.mean(1)
    wide = r0 - l0
    cap = (2 * m - left_side - r).mean(2)
    # The neighbouring planes should each have a coherent colour. Include
    # signed changes, ridge capping and the continuation in both directions.
    dev = abs(left_side - l0).mean((1, 2)) + abs(r - r0).mean((1, 2))
    ext = np.array([[-0.65, -0.32], [0.32, 0.65]])
    ends = (
        np.stack([a, b], axis=1)[:, :, None, None]
        + ext[None, :, :, None, None] * u[:, None, None, None]
        + normal[:, None, None, None] * np.array([-0.22, 0.22])[None, None, None, :, None]
    )
    beyond = samples(rgb, ends, g, offset)
    continued = np.mean(abs(beyond[:, :, :, 0] - beyond[:, :, :, 1]), axis=(2, 3))
    return np.column_stack(
        [
            u,
            colour,
            abs(colour).mean(1),
            contrast.mean(1),
            contrast.std(1),
            abs(wide.mean(1)).mean(1),
            cap.mean(1),
            abs(cap).mean(1),
            np.mean(abs(left_side - l0), axis=(1, 2)),
            np.mean(abs(r - r0), axis=(1, 2)),
            dev,
            np.mean(abs(edge.mean(1)), axis=1) / (contrast.mean(1) + 3),
            continued,
            np.mean(contrast[:, :7], axis=1),
            np.mean(contrast[:, 8:], axis=1),
            np.mean(contrast > 10, axis=1),
            np.mean(abs(wide), axis=(1, 2)),
            left_side.mean((1, 2)),
            r.mean((1, 2)),
            left_side.mean(2).std(1),
            r.mean(2).std(1),
            np.mean(
                np.minimum(left_side[:, :, 0] - left_side[:, :, 1], r[:, :, 0] - r[:, :, 1]), axis=1
            ),
        ]
    )


def features(rgb, p, shape, geo, segments, g, delta):
    a, left, right = p.transpose(1, 0, 2)
    foot = (left + right) / 2
    arm = p[:, 1:] - a[:, None]
    width = norm(right - left, axis=1)
    run = norm(foot - a, axis=1)
    lens = norm(arm, axis=2)
    pts, dirs, inside, _ = geo
    ring = np.asarray(shape.exterior.coords)
    rim = np.stack([ring[:-1], ring[1:]], axis=1)
    _, gap = base.first.nearest_rim(p.reshape(-1, 2), rim)
    gap = gap.reshape(-1, 3)
    # Compare the equal-height solution to both eave corners as a pair.
    dist = norm(p[:, 1:, None] - pts, axis=3)
    vertex = dist.min(2, initial=20)
    reflex = dist[:, :, inside].min(2, initial=20)
    score = -(units(arm) @ dirs[inside].T) * np.exp(-dist[:, :, inside] / 0.4)
    aligned = score.max(2, initial=0)
    columns = [
        width,
        run,
        2 * run / width,
        np.min(lens, axis=1) / np.max(lens, axis=1),
        (units(arm)[:, 0] * units(arm)[:, 1]).sum(1),
        np.max(abs(units(foot - a) @ frame(shape).T), axis=1),
        gap[:, 0],
        gap[:, 0] / run,
    ]
    for f in [gap[:, 1:], vertex, reflex, aligned]:
        columns.extend([np.min(f, axis=1), np.max(f, axis=1)])
    targets = np.vstack([np.stack([a, z], axis=1) for z in (left, right, foot)])
    sides = statistics(rgb, targets, g, delta)
    if len(segments):
        d = targets[:, 1] - targets[:, 0]
        u = units(d)
        rel = segments[None] - targets[:, None, :1]
        lateral = abs(cross(rel, u[:, None, None])).mean(2)
        along = (rel * u[:, None, None]).sum(3) / norm(d, axis=1)[:, None, None]
        angle = abs(u @ units(segments[:, 1] - segments[:, 0]).T)
        quality = np.exp(-lateral / 0.26 - (1 - angle) / 0.034)
        lo, hi = along.min(2), along.max(2)
        coverage = (np.clip(hi, 0, 1) - np.clip(lo, 0, 1)) * quality
        extra = np.column_stack(
            [
                coverage.max(1),
                np.max(quality * np.exp(-abs(lo) / 0.15), axis=1),
                np.max(quality * np.exp(-abs(hi - 1) / 0.15), axis=1),
            ]
        )
    else:
        extra = np.zeros((len(sides), 3))
    left_side, r, spine = np.split(np.hstack([sides, extra]), 3)
    # Three-way colour closure at the junction. A cast shadow crossing
    # the entire roof gives nearly the same response beyond an arm.
    columns.extend(
        [
            left_side,
            r,
            spine,
            np.minimum(left_side, r),
            np.maximum(left_side, r),
            abs(left_side[:, 22] - spine[:, 21]),
            abs(r[:, 21] - spine[:, 22]),
            abs(left_side[:, 21] - r[:, 22]),
            abs(left_side[:, 5] + r[:, 5] - spine[:, 5]),
        ]
    )
    return np.column_stack(columns).astype("f4")


def bank(photo, roof, g, offset):
    rgb = np.array(photo.convert("RGB"))
    shape = scale(Polygon(roof.exterior), xfact=g, yfact=g, origin=(0, 0))
    geo = corners(shape)
    seg = image_segments(rgb, offset, g)
    p = plane_sets(shape, seg, geo)
    if not len(p):
        return EMPTY, None
    return p, features(rgb, p, shape, geo, seg, g, offset)


@cache
def weights():
    path = MODEL.with_suffix(".npz")
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    if (
        card["version"] != VERSION
        or sha256(path.read_bytes()).hexdigest() != card["sha256"]
        or card["parent"] != parent.weights()[0]["sha256"]
    ):
        raise ValueError("Unregistered plane intersections")
    with np.load(path, allow_pickle=False) as data:
        return card, dict(data)


def can_fit(graph, shape, g):
    return (
        not graph.get("planeIntersections")
        and not graph.get("pitchReturns")
        and parent.eligible({**graph, "valleyStops": None}, shape, g)
    )


def hard_edges(graph):
    return graph["lines"] + [
        q for q in graph.get("visibleSeams", []) if q.get("faces") or not q.get("reviewOnly")
    ]


def move_meeting(graph, shape, g, origin, target):
    """Move a shared vertex and its incident cells together or leave all intact."""
    from shapely.ops import unary_union

    if (
        not 0.15 <= norm(target - origin) <= 1.05
        or shape.boundary.distance(Point(target / g)) * g < 0.45
    ):
        return
    incident = set()
    for q in hard_edges(graph):
        pts = np.asarray(q["points"]) * g
        if norm(pts - origin, axis=1).min() > 0.018:
            if LineString(pts).distance(Point(origin)) < 0.02:
                return
            continue
        if len(pts) != 2:
            return
        end = parent.tip_line(q, origin, g)[1]
        if norm(end - target) < 0.23:
            return
        if q["kind"] != "unclassified" and units(end - target) @ units(end - origin) < 0.962:
            return
        incident.add(q["id"])
    if len(incident) < 2:
        return

    def moved(points):
        a = np.array(points, dtype=float)
        mask = norm(a * g - origin, axis=1) < 0.018
        if not mask.any():
            return points
        a[mask] = target / g
        return a.tolist()

    def adjust(q):
        return {**q, "points": moved(q["points"])} if q["id"] in incident else q

    out = {
        **graph,
        "lines": list(map(adjust, graph["lines"])),
        "visibleSeams": list(map(adjust, graph.get("visibleSeams", []))),
        "apexes": [{**a, "point": moved([a["point"]])[0]} for a in graph.get("apexes", [])],
    }
    if not parent.parent.legal(hard_edges(out), incident, shape, g):
        return
    before = []
    after = []
    faces = []
    for f in graph.get("roofFaces", []):
        ring = moved(f["ring"])
        if ring == f["ring"]:
            faces.append(f)
            continue
        a = Polygon(f["ring"], f.get("holes", []))
        b = Polygon(ring, f.get("holes", []))
        if not a.is_valid or not b.is_valid or b.area < 0.5 * a.area:
            return
        before.append(a)
        after.append(b)
        faces.append({**f, "ring": ring, "areaM2": round(b.area * g * g, 4)})
    if before:
        if abs(sum(z.area for z in before) - sum(z.area for z in after)) * g * g > 0.001:
            return
        if unary_union(before).symmetric_difference(unary_union(after)).area * g * g > 0.001:
            return
    for q in hard_edges(out):
        if q["id"] not in incident:
            continue
        for f in faces:
            if f["id"] in q.get("faces", []) and not Polygon(
                f["ring"], f.get("holes", [])
            ).boundary.buffer(0.025 / g).covers(LineString(q["points"])):
                return
    return {**out, "roofFaces": faces}


def merge_untyped(graph, span, g):
    """Remove only provisional partitions crossed by a new continuous crease.
    Preserve typed face boundaries and their adjacency."""
    from shapely.errors import GEOSException
    from shapely.ops import unary_union

    seams = graph.get("visibleSeams", [])
    remove = set()
    for q in seams:
        if q.get("faces") and span.crosses(LineString(q["points"])):
            if q["kind"] != "unclassified" or len(q["faces"]) != 2:
                return
            remove.update(q["faces"])
    if not remove:
        return graph
    cells = [v for v in graph.get("roofFaces", []) if v["id"] in remove]
    if len(cells) != len(remove) or len(cells) > 6:
        return
    if any(
        len(remove.intersection(q.get("faces", []))) > 1 and q["kind"] != "unclassified"
        for q in hard_edges(graph)
    ):
        return
    shapes = [Polygon(f["ring"], f.get("holes", [])) for f in cells]
    if any(not f.is_valid for f in shapes):
        return
    try:
        merged = unary_union(shapes)
    except GEOSException:
        return
    if (
        merged.geom_type != "Polygon"
        or not merged.is_valid
        or abs(merged.area - sum(p.area for p in shapes)) * g * g > 0.002
    ):
        return
    key = min(remove)
    union = dict(
        id=key,
        ring=list(map(list, merged.exterior.coords[:-1])),
        holes=[list(map(list, h.coords[:-1])) for h in merged.interiors],
        areaM2=round(merged.area * g * g, 4),
        subdivisionPending=True,
    )

    def remap(q):
        q = dict(q)
        if q.get("faces"):
            q["faces"] = [key if s in remove else s for s in q["faces"]]
        if q.get("openInFace") in remove:
            q["openInFace"] = key
        return q

    return {
        **graph,
        "lines": list(map(remap, graph["lines"])),
        "roofFaces": [v for v in graph["roofFaces"] if v["id"] not in remove] + [union],
        "visibleSeams": [
            remap(q) for q in seams if len(remove.intersection(q.get("faces", []))) < 2
        ],
    }


def add_arm(graph, shape, g, path, value):
    from .intersecting_pitch_valleys import key_for

    span = LineString(path / g)
    if not shape.buffer(0.001 / g).covers(span) or span.length * g < 1.38:
        return
    if not base.independent(path, graph["lines"], g):
        return
    revised = merge_untyped(graph, span, g)
    if not revised:
        return
    line = dict(
        id="plane-valley-" + key_for(path / g),
        kind="valley",
        points=(path / g).tolist(),
        source="intersecting planes",
        score=round(float(value), 5),
    )
    if not parent.parent.legal(hard_edges(revised) + [line], {line["id"]}, shape, g):
        return
    faces = revised.get("roofFaces", [])
    if faces:
        for f in faces:
            cell = Polygon(f["ring"], f.get("holes", []))
            if (
                cell.buffer(0.025 / g).covers(span)
                and cell.boundary.distance(span.interpolate(0.5, normalized=True)) * g > 0.23
            ):
                line["openInFace"] = f["id"]
                faces = [{**v, "subdivisionPending": True} if v is f else v for v in faces]
                break
        else:
            return
    return {**revised, "lines": revised["lines"] + [line], "roofFaces": faces}


def find_arm(graph, g, tip, foot):
    candidates = []
    for q in base.previous(graph):
        a, b = parent.tip_line(q, tip, g)
        if norm(b - foot) > 0.94 or norm(a - tip) > 1.12:
            continue
        if units(b - a) @ units(foot - tip) < 0.95:
            continue
        candidates.append((norm(b - foot) + norm(a - tip), q, a))
    if candidates:
        _, q, a = min(candidates, key=lambda v: v[0])
        return q, a
    return None, None


def paired(graph, shape, g, p, value, policy):
    tip, left, right = p
    (q, a), (r, b) = [find_arm(graph, g, tip, v) for v in (left, right)]
    if q is not None and r is not None:
        if q is r or norm(a - b) > 0.015 or value < policy["move"]:
            return
        # Both plane outlets must be observed. The common junction is
        # free to move, never the two observed corners.
        if any(shape.exterior.distance(Point(z / g)) * g > 0.055 for z in (left, right)):
            return
        if any(norm(parent.tip_line(v, w, g)[0] - w) > 0.34 for v, w in [(q, left), (r, right)]):
            return
        if any(
            v.get("kind") == "ridge" and LineString(v["points"]).distance(Point(a / g)) * g < 0.06
            for v in graph["lines"]
        ):
            return
        return move_meeting(graph, shape, g, a, tip)
    if q is not None or r is not None:
        if value < policy["one"]:
            return
        node, foot = (a, right) if q is not None else (b, left)
        if norm(node - tip) > 0.85:
            return
        return add_arm(graph, shape, g, np.array([node, foot]), value)
    if value < policy["both"]:
        return
    h = add_arm(graph, shape, g, p[[0, 1]], value)
    if h:
        return add_arm(h, shape, g, p[[0, 2]], value)


def eave_intersection(graph, shape, g, c, policy):
    """Meet the first transverse crest, without running over a nearer roof."""
    if (
        c["value"] < policy["stop"]
        or c["second"] < 0.42
        or graph["roofForm"]["family"] != "pitched"
    ):
        return
    a, t, axis = [np.asarray(c[k]) for k in ("start", "tip", "axis")]
    if units(t - a) @ axis < 0.982:
        return
    if any(norm(np.asarray(v["points"]) * g - a, axis=1).min() < 0.36 for v in graph["lines"]):
        return
    ray = LineString([a, a + axis * (norm(t - a) + 0.97)])
    hits = []
    for v in graph["lines"]:
        edge = np.array(v["points"]) * g
        hit = ray.intersection(LineString(edge))
        if hit.is_empty:
            continue
        if hit.geom_type != "Point":
            return
        hits.append((ray.project(hit), v, np.array(hit.coords[0])))
    if not hits:
        return
    size, v, node = min(hits, key=lambda x: x[0])
    if v["kind"] not in ("ridge", "hip") or norm(node - t) > 0.82 or size < 2.05:
        return
    u = units(np.subtract(*np.asarray(v["points"])[[0, -1]]))
    if abs(u @ axis) > 0.85:
        return
    end = parent.tip_line(v, node, g)[0]
    if norm(end - node) < 0.18:
        node = end
    else:
        node = node - 1e-9 * axis
    return add_arm(graph, shape, g, np.array([a, node]), c["value"])


def cross_gable(graph, shape, g, photo, offset):
    """A small opposing gable can leave a short, untyped link between
    an off-centre ridge and the common point of four diagonals. Fit the
    crest as a single axis and require evidence on all four quadrants."""
    if graph["roofForm"]["family"] != "mixed" or graph.get("roofFaces") or graph.get("apexes"):
        return
    # Ignore sub-pixel slits in tessellated eaves, never real openings.
    shape = Polygon(shape.exterior, [h for h in shape.interiors if Polygon(h).area * g * g > 0.025])
    lines = graph["lines"]
    seams = graph.get("visibleSeams", [])
    if len(base.previous(graph)) != 1 or not seams:
        return
    q = base.previous(graph)[0]
    axes = frame(shape)
    rgb = np.asarray(photo.convert("RGB"))
    for seam in seams:
        if (
            not seam.get("reviewOnly")
            or seam.get("possibleKind") != "valley"
            or len(seam["points"]) != 2
        ):
            continue
        node, old = parent.tip_line(seam, np.asarray(q["points"][0]) * g, g)
        if norm(np.array(q["points"]) * g - old, axis=1).min() < 0.02:
            node, old = old, node
        start, end = parent.tip_line(q, node, g)
        if norm(start - node) > 0.02 or not 0.12 < norm(node - old) < 1.05:
            continue
        linked = [v for v in lines if norm(np.array(v["points"]) * g - old, axis=1).min() < 0.02]
        if len(linked) != 2 or any(v["kind"] != "ridge" or len(v["points"]) != 2 for v in linked):
            continue
        ends = np.array([parent.tip_line(v, old, g)[1] for v in linked])
        radii = norm(ends - old, axis=1)
        if (
            radii.min() < 3.0
            or radii.max() > 1.5 * radii.min()
            or units(ends[0] - old) @ units(ends[1] - old) > -0.997
        ):
            continue
        if any(shape.exterior.distance(Point(v / g)) * g > 0.26 for v in ends):
            continue
        axis = axes[(axes @ units(ends[0] - old)).argmax()]
        if axis @ units(ends[0] - old) < 0.996:
            continue
        # Intersect the straight crest with the two eaves again.
        cut = LineString(
            [node - 2 * radii.max() * axis, node + 2 * radii.max() * axis]
        ).intersection(LineString(np.array(shape.exterior.coords) * g))
        if cut.geom_type != "MultiPoint":
            continue
        pts = np.array([p.coords[0] for p in cut.geoms])
        far = pts[norm(pts[:, None] - ends, axis=2).argmin(0)]
        if norm(far - ends, axis=1).max() > 1.1:
            continue
        span = norm(far - node, axis=1)
        length = float(np.mean(span) / np.sqrt(2))
        directions = units(axes + np.roll(axes, 1, axis=0))
        main = (directions @ units(end - node)).argmax()
        if directions[main] @ units(end - node) < 0.975 or abs(length - norm(end - node)) > 0.94:
            continue
        joins = [
            v
            for v in lines
            if v is not q and norm(np.asarray(v["points"]) * g - end, axis=1).min() < 0.02
        ]
        if len(joins) != 1 or joins[0]["kind"] != "hip" or len(joins[0]["points"]) != 2:
            continue
        hip = joins[0]
        anchor = parent.tip_line(hip, end, g)[1]
        # Half-span from the gable width. An edge or cap must be present
        # independently on each arm, including its distal half.
        tips = node + directions * length
        if norm(tips[main] - end) > 1.06 or norm(tips[main] - anchor) < 1.0:
            continue
        if min(shape.boundary.distance(Point(p / g)) * g for p in tips) < 0.55:
            continue
        evidence = [
            parent.parent.scan(rgb, g, np.array([node, t]) / g + offset, limit=0.28) for t in tips
        ]
        if any(z["before"] < 7 or z["after"] < 13 for z in evidence):
            continue
        if any(
            parent.parent.scan(rgb, g, np.array([0.5 * (node + t), t]) / g + offset, limit=0.25)[
                "after"
            ]
            < 8
            for t in tips
        ):
            continue
        adjusted = {v["id"]: np.array([node, w]) for v, w in zip(linked, far, strict=True)}
        adjusted[q["id"]] = np.array([node, tips[main]])
        adjusted[hip["id"]] = np.array([tips[main], anchor])
        revised = [
            {**v, "points": (adjusted[v["id"]] / g).tolist()} if v["id"] in adjusted else v
            for v in lines
        ]
        h = {**graph, "lines": revised, "visibleSeams": [v for v in seams if v is not seam]}
        if not parent.parent.legal(hard_edges(h), set(adjusted), shape, g):
            continue
        for k, t in enumerate(tips):
            if k != main:
                h = add_arm(h, shape, g, np.array([node, t]), min(0.95, evidence[k]["after"] / 44))
                if not h:
                    break
        if h:
            return h


def display_fit(graph, photo, g, fit):
    if not fit:
        return
    rgb = np.asarray(photo.convert("RGB"))
    shift = np.array(fit["offset"])
    support = []
    for v in graph["lines"]:
        p = np.array(v["points"])
        if len(p) == 2 and norm(p[1] - p[0]) * g >= 1.6:
            support.append(
                [parent.parent.scan(rgb, g, p + dx, limit=0)["before"] for dx in (0, shift)]
            )
    if len(support) >= 3:
        old, new = np.asarray(support).T
        if (new > old).mean() < 0.6 or np.minimum(new, 42).mean() < np.minimum(old, 42).mean():
            return
    return {**fit, "interior": np.round(support, 4).tolist()}


def apply(graph, shape, g, candidates, votes, policy):
    h = graph
    for c in candidates:
        if c["value"] < min(policy["move"], policy["both"], policy["one"]):
            break
        changed = paired(h, shape, g, np.asarray(c["points"]), c["value"], policy)
        if changed:
            h = changed
            break
    for c in sorted(votes, key=lambda v: -v["value"]):
        revised = eave_intersection(h, shape, g, c, policy)
        if revised:
            h = revised
    return h


def revise(graph, photo, shape, g):
    if not can_fit(graph, shape, g):
        return graph
    card, trees = weights()
    fit = registration.locate(photo, shape, g)
    offset = np.array(fit["offset"] if fit else [0.0, 0.0])
    p, x = bank(photo, shape, g, offset)
    candidates = []
    if len(p):
        score = parent.parent.parent.probability(x, trees)
        candidates = [
            dict(value=float(score[i]), points=p[i])
            for i in np.argsort(-score, kind="stable")
            if score[i] > 0.01
        ]
    data = (
        parent.evidence(graph, photo, shape, g, parent.weights()[1])
        if graph["roofForm"]["family"] == "pitched"
        else None
    )
    h = cross_gable(graph, shape, g, photo, offset) or apply(
        graph, shape, g, candidates, data[0] if data else [], card["policy"]
    )
    fit = display_fit(graph, photo, g, fit)
    if h is graph and not fit:
        return graph
    old = {v["id"]: v for v in graph["lines"]}
    new = {v["id"]: v for v in h["lines"]}
    info = dict(
        version=VERSION,
        alignment=fit,
        drawn={k: q["score"] for k, q in new.items() if k not in old},
        fitted=[k for k, q in new.items() if k in old and q != old[k]],
        review={k: "uncertain role" for k in old if k not in new},
    )
    if h is not graph:
        h = {
            **h,
            "faceAudit": {
                **h.get("faceAudit", {}),
                "status": "needs review",
                "openFolds": sum(bool(q.get("openInFace")) for q in new.values()),
                "uncertainBoundaries": len(h.get("visibleSeams", [])),
            },
        }
    return {**h, "planeIntersections": info}


def drawing(graph, photo, roof, g):
    before = parent.drawing(graph, photo, roof, g)
    return revise(before, photo, base.first.active(roof, before), g)


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    trial = include_wing_spans == "plane-intersections"
    before = parent.for_scene(
        root,
        scene,
        photo,
        roof,
        g,
        graph,
        include_wing_spans="valley-stops" if trial else include_wing_spans,
        **options,
    )
    if not trial or options.get("lock_eave"):
        return before
    return revise(before, photo, base.first.active(roof, before), g)
