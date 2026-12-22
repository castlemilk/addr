"""Individually supported valleys between creases, eaves and internal junctions."""

import hashlib
import json
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from shapely import covers, linestrings
from shapely.affinity import scale

from . import first_valley_junctions as first
from . import roof_valley_forks as pairs
from . import wing_valley_spans as wings
from .intersecting_pitch_evidence import corners, cross, observed, units
from .roof_terrace_evidence import RoofImage

VERSION = "valley-outlets-v1"
MODEL = Path(first.MODEL).with_name(VERSION)


def strands(view, g):
    # Preserve axis-aligned channels as well as diagonal pitch intersections.
    raw = wings.image_edges(view, g)
    gray = cv2.createCLAHE(clipLimit=2, tileGridSize=(5, 5)).apply(view.gray)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is not None:
        seg = lines.reshape(-1, 2, 2)
        available = view.sample(view.distance, seg, [0], 9).reshape(-1, 9)
        seg = seg[(available > 0.22).mean(1) >= 0.75]
        raw = np.concatenate([raw, (seg / view.scale + view.origin) * g])
    size = np.linalg.norm(raw[:, 1] - raw[:, 0], axis=1)
    raw = raw[np.argsort(-size, kind="stable")[: int((size >= 1.1).sum())]]
    return raw[wings.unique(raw, 0.34)[:90]]


def pool(shape, rim, edges, points, inside, nodes):
    if not len(edges):
        return first.EMPTY
    # Pair endpoints, not whole valleys. Each arm can end on an interior crease.
    near = np.concatenate((points[inside], nodes))
    paths = [edges]
    v = edges[:, 1] - edges[:, 0]
    if len(near):
        size = np.linalg.norm(v, axis=1)
        u = units(v)
        pos = near[None] - edges[:, None, 0]
        offset = abs(cross(pos, u[:, None]))
        t = (pos * u[:, None]).sum(2)
        adjusted = edges.copy()
        for end in (0, 1):
            dist = abs(t - end * size[:, None])
            cost = offset + 0.21 * dist
            ok = (offset < 0.46) & (dist < np.minimum(2.1, 0.45 * size + 0.35)[:, None])
            k = np.where(ok, cost, np.inf).argmin(1)
            valid = ok.any(1)
            adjusted[valid, end] = near[k[valid]]
        paths.append(adjusted)
    # Use the first transverse hit along the crease, including an interior stop just before the eave.
    feet, d = first.nearest_rim(edges.reshape(-1, 2), rim)
    paths.append(np.where((d < 0.48)[:, None], feet, edges.reshape(-1, 2)).reshape(-1, 2, 2))
    paths.append(first.rim_spans(edges, rim, nodes))
    paths = np.concatenate(paths)
    size = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1)
    paths = paths[(size >= 1.35) & (size < 45)]
    if not len(paths):
        return first.EMPTY
    paths = paths[wings.unique(paths, 0.21)[:320]]
    return paths[covers(shape.buffer(0.0005), linestrings(paths))]


def describe(view, g, paths, edges, rim, points, axes, inside, nodes):
    # Rows are invariant under reversing an arm.
    vec = paths[:, 1] - paths[:, 0]
    length = np.linalg.norm(vec, axis=1)
    u = units(vec)
    feet, depth = first.nearest_rim(paths.reshape(-1, 2), rim)
    depth = depth.reshape(-1, 2)
    theta = np.arctan2(u[:, 1], u[:, 0])
    diagonal = abs(np.sin(2 * (theta - view.axis)))
    base = [length, diagonal, depth.min(1), depth.max(1)]
    endpoint = []
    direction = np.stack([u, -u], 1).reshape(-1, 2)
    ends = paths.reshape(-1, 2)
    for mask in (inside, ~inside):
        if not mask.any():
            gap = np.full(len(ends), 40.0)
            align = np.zeros(len(ends))
        else:
            dist = np.linalg.norm(ends[:, None] - points[mask], axis=2)
            gap = dist.min(1)
            align = (np.exp(-dist) * np.maximum(0, direction @ axes[mask].T)).max(1)
        endpoint.extend([gap, align])
    endpoint.append(
        np.linalg.norm(ends[:, None] - nodes, axis=2).min(1)
        if len(nodes)
        else np.full(len(ends), 40.0)
    )
    # Keep extent, junction angles, and the polarity of the two adjacent planes.
    if len(edges):
        unit = units(edges[:, 1] - edges[:, 0])
        angle = abs(u @ unit.T)
        delta = edges[None] - paths[:, None, :1]
        sideways = abs(cross(delta, u[:, None, None])).mean(2)
        along = (delta * u[:, None, None]).sum(3)
        run = np.clip(
            np.minimum(length[:, None], along.max(2)) - np.maximum(0, along.min(2)), 0, None
        )
        strength = np.exp(-sideways / 0.26 - (1 - angle) / 0.02) * run / length[:, None]
        base.extend([strength.max(1), strength.sum(1)])
        distance = np.linalg.norm(ends[:, None, None] - edges[None], axis=3).min(2)
        cos = abs(direction @ unit.T)
        proximity = np.exp(-distance / 0.36)
        for factor in (1 - cos, abs(cos - 0.71) < 0.13):
            endpoint.append((proximity * factor).max(1))
    else:
        base.extend([length * 0, length * 0])
        endpoint.extend([np.zeros(len(ends)), np.zeros(len(ends))])
    parts = np.column_stack(endpoint).reshape(-1, 2, len(endpoint))
    segment = (paths / g - view.origin) * view.scale
    distance = view.sample(view.distance, segment, [-0.6, 0, 0.6], 19)
    centre = distance[:, :, 1]
    trough = np.minimum(distance[:, :, 0], distance[:, :, 2]) - centre
    base.extend([centre.mean(1), centre.max(1), trough.mean(1), trough.max(1)])
    # Cross-sections at four physical scales and along-line consistency.
    offsets = [-1.25, -0.61, -0.32, -0.155, 0, 0.155, 0.32, 0.61, 1.25]
    samples = view.sample(view.rgb, segment, offsets, 21)
    gray = samples @ np.array([0.299, 0.587, 0.114], dtype="f4")
    centre = gray[:, :, 4]
    signal = [centre.mean(1), centre.std(1), abs(np.diff(centre, axis=1)).mean(1)]
    for j in range(4):
        a, b = gray[:, :, j], gray[:, :, -1 - j]
        diff = b - a
        dark = np.minimum(a, b) - centre
        diff_color = samples[:, :, -1 - j] - samples[:, :, j]
        color = np.linalg.norm(diff_color - diff[:, :, None], axis=2)
        grad = b.mean(1) - a.mean(1)
        signal.extend(
            [
                abs(grad),
                abs(diff).mean(1),
                diff.std(1),
                abs(np.sign(diff).mean(1)),
                dark.mean(1),
                dark.std(1),
                (dark > 3).mean(1),
                (dark < -7).mean(1),
                color.mean(1),
                color.std(1),
                np.minimum(a.std(1), b.std(1)),
                np.maximum(a.std(1), b.std(1)),
                grad * u[:, 0],
                grad * u[:, 1],
            ]
        )
    return np.column_stack([*base, parts.min(1), parts.max(1), *signal]).astype("f4")


def observe(photo, roof, g, existing=None):
    view = RoofImage(photo, roof, g)
    shape = scale(roof, xfact=g, yfact=g, origin=(0, 0))
    rim = np.concatenate(
        [
            np.stack((r.coords[:-1], r.coords[1:]), axis=1)
            for r in [shape.exterior, *shape.interiors]
        ]
    )
    points, axes, inside, _ = corners(shape)
    _, nodes = observed(view, g)
    edges = strands(view, g)
    paths = pool(shape, rim, edges, points, inside, nodes)
    n = len(paths)
    if existing is not None and len(existing):
        paths = np.concatenate([paths, existing])
    if not len(paths):
        return first.EMPTY, np.empty((0, 0)), n
    return paths, describe(view, g, paths, edges, rim, points, axes, inside, nodes), n


def logits(x, head):
    idx = np.arange(len(x))[:, None]
    ids = np.broadcast_to(head["roots"], (len(x), len(head["roots"]))).copy()
    for _ in range(int(head["depth"]) + 1):
        feat = head["feature"][ids]
        leaf = feat < 0
        if leaf.all():
            break
        left = x[idx, np.maximum(0, feat)] <= head["cut"][ids]
        ids = np.where(leaf, ids, np.where(left, head["left"][ids], head["right"][ids]))
    return head["bias"] + head["value"][ids].sum(1)


def active(graph, shape, g):
    return (
        pairs.folds.allowed(graph, shape, g)
        and not graph.get("roofAttachments")
        and graph.get("roofForm", {}).get("family") in ("unresolved", "mixed", "pitched")
        and not graph.get("interiorValleys")
        and not any(
            v.get("heightSource") or v.get("source") in ("human", "reviewer")
            for v in graph.get("lines", [])
        )
    )


def previous(graph):
    return [q for q in graph["lines"] if q["kind"] == "valley" and len(q["points"]) == 2]


def candidates(graph, photo, shape, g):
    if not active(graph, shape, g):
        return first.EMPTY, np.empty((0, 0)), 0
    old = np.asarray([q["points"] for q in previous(graph)]).reshape(-1, 2, 2) * g
    return observe(photo, shape, g, old)


def ranked(x, head, n):
    if not len(x):
        return np.empty(0)
    # These channels are independent of the roof ID, survey height and map coordinates.
    signals = np.column_stack(
        [
            x[:, 18],
            (x[:, 10] < 0.6),
            x[:, 20],
            (x[:, 2] > 0.45) & (x[:, 21] < 0.4),
            x[:, 3] < 0.55,
            x[:, 0] < 1.75,
            (x[:, 4] < 0.12) & (x[:, 14] > 0.55),
        ]
    )
    margin = logits(x, head)
    # A candidate that has already survived the layout search is a different
    # population. Corner alignment helps retain existing joins. Re-awarding it
    # on the remaining branches instead favours false, near-parallel copies.
    novel = np.column_stack(
        [
            x[:n, 10] < 0.7,
            x[:n, 20],
            x[:n, 9] > 0.14,
            x[:n, 8] > -0.08,
            x[:n, 4] < 0.48,
            x[:n, 59] > -20,
            x[:n, 3] < 0.75,
            x[:n, 0] > 9,
            x[:n, 14] < 0.2,
            x[:n, 21] < 0.38,
            np.clip((x[:n, 0] - 3.0) / 3.0, -0.5, 1.0),
            (x[:n, 15] + x[:n, 16]).clip(0.0, 1.0),
            (x[:n, 2] < 0.1) & (x[:n, 14] > 0.5) & (x[:n, 22] < 0.2),
        ]
    )
    margin[:n] += novel @ head["continuation"][:-1]
    margin[n:] += signals[n:] @ head["geometry"]
    return 1 / (1 + np.exp(-margin))


@cache
def registered():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    path = MODEL.with_suffix(".npz")
    if (
        card["version"] != VERSION
        or hashlib.sha256(path.read_bytes()).hexdigest() != card["sha256"]
    ):
        raise ValueError("Unregistered valley weights")
    with np.load(path, allow_pickle=False) as w:
        return card, dict(w)


def independent(path, lines, g):
    existing = np.asarray([np.asarray(v["points"])[[0, -1]] for v in lines]).reshape(-1, 2, 2) * g
    if not len(existing):
        return True
    if pairs.folds.same_branch(path, existing, tolerance=0.76).any():
        return False
    return not pairs.folds.conflicts(path / g, lines, g)


def insert(graph, path, roof, g, score):
    from shapely.geometry import LineString

    from .intersecting_pitch_valleys import key_for

    # Keep conflicts out of the automatic drawing. A rejected role remains a real
    # subdivision in the geometry until a subsequent face split is certified.
    hard = [
        line
        for line in graph.get("visibleSeams", [])
        if not line.get("reviewOnly") or line.get("faces")
    ]
    if not independent(path, graph["lines"] + hard, g):
        return None
    if not graph.get("roofFaces"):
        return first.insert(graph, path / g, roof, g, score)
    segment = LineString(path / g)
    if not roof.buffer(0.0005 / g).covers(segment):
        return None
    for face in graph["roofFaces"]:
        from shapely.geometry import Polygon

        cell = Polygon(face["ring"], face.get("holes", []))
        if not cell.buffer(0.06 / g).covers(segment):
            continue
        if cell.boundary.distance(segment.interpolate(0.5, normalized=True)) * g < 0.30:
            continue
        # A photographed seam inside one inferred face can stop at an interior junction.
        # Flag the face as needing subdivision rather than fabricating its missing edges.
        line = dict(
            id="interior-valley-" + key_for(path / g),
            kind="valley",
            points=(path / g).round(6).tolist(),
            openInFace=face["id"],
            source="photographed valley",
            score=round(float(score), 5),
        )
        faces = [
            {**v, "subdivisionPending": True} if v["id"] == face["id"] else v
            for v in graph["roofFaces"]
        ]
        audit = graph.get("faceAudit", {})
        return {
            **graph,
            "lines": [*graph["lines"], line],
            "roofFaces": faces,
            "faceAudit": {
                **audit,
                "status": "needs review",
                "openFolds": audit.get("openFolds", 0) + 1,
            },
            "status": "partial_trace",
        }
    return None


def joint_offers(p, x, scores, head, minimum):
    """A two-arm return needs evidence for each arm and for the common stop."""
    from .valley_branch_pairs import propose

    options = propose(p, x)
    if options is None:
        return []
    index, paths, features = options
    joint = logits(features, {k[5:]: v for k, v in head.items() if k.startswith("pair_")})
    s = scores[index].clip(0.0001, 0.9999)
    strong = s.max(1)
    weak = s.min(1)
    choose = (strong > 0.5) & (weak > 0.12) & (joint > -1.65)
    margin = np.log(s / (1 - s))
    # Reject a bright cap or gutter on a square roof even if its partner looks strong.
    delta = np.column_stack(
        (
            margin.max(1),
            margin.min(1),
            features[:, 0] < 0.13,
            weak > 0.25,
            features[:, 6] > 0.30,
            features[:, 5] < 0.55,
        )
    )
    reliability = 1 / (1 + np.exp(-joint - delta @ head["joint"]))
    ranked = np.where(choose, reliability, -1.0)
    return [
        (ranked[i], paths[i])
        for i in np.argsort(-ranked, kind="stable")[:24]
        if ranked[i] >= minimum
    ]


def crest_return(arms, graph, shape, g, p, x, scores):
    """Continue both folds across a common ridge only with evidence on all four sides."""
    from shapely.geometry import LineString, Point
    from shapely.ops import nearest_points

    if graph["roofForm"]["family"] != "pitched":
        return None
    ridge = [LineString(v["points"]) for v in graph["lines"] if v["kind"] == "ridge"]
    if not ridge:
        return None
    centre = Point(arms[0, 0] / g)
    axis = min(ridge, key=centre.distance)
    if centre.distance(axis) * g > 0.42:
        return None
    stop = np.asarray(nearest_points(centre, axis)[1].coords[0]) * g
    if min(np.linalg.norm(np.asarray(axis.coords)[[0, -1]] * g - stop, axis=1)) < 1.0:
        return None
    spine = units(np.diff(np.array(axis.coords)[[0, -1]], axis=0)[0])
    if not shape.covers(Point(stop / g)):
        return None
    opposite = []
    for end in arms[:, 1]:
        if shape.exterior.distance(Point(end / g)) * g > 0.8:
            return None
        u = units(stop - end)
        if not 0.5 < abs(u @ spine) < 0.87:
            return None
        size = np.linalg.norm(stop - end)
        ray = LineString([stop / g, (stop + u * size * 1.45) / g])
        edge = ray.intersection(shape.exterior)
        if edge.geom_type != "Point" or edge.is_empty:
            return None
        far = np.array(edge.coords[0]) * g
        length = np.linalg.norm(far - stop)
        if not 0.77 < size / length < 1.3:
            return None
        # A mirror alone is insufficient. Require the photographed seam to start
        # at this crest, and to support at least half of the opposite run.
        along = (p - stop) @ u
        side = abs(cross(p - stop, u))
        supported = (
            (scores > 0.1) & (x[:, 4] > 0.5) & (side.max(1) < 0.46) & (abs(along.min(1)) < 0.65)
        )
        supported &= (along.max(1) > 0.48 * length) & (along.max(1) < length + 0.48)
        if not supported.any():
            return None
        opposite.append(far)
    return np.asarray([[stop, end] for end in [*arms[:, 1], *opposite]])


def seated(path, roof, lines, g):
    """Require an outlet and a second endpoint at a known fold for an isolated line."""
    from shapely.geometry import LineString, Point

    ends = [Point(t / g) for t in path]
    rim = [roof.boundary.distance(t) * g for t in ends]
    for q in lines:
        if q["kind"] not in ("ridge", "hip"):
            continue
        geometry = LineString(q["points"])
        if any(rim[i] <= 0.8 and geometry.distance(ends[1 - i]) * g < 0.33 for i in (0, 1)):
            return True
    return False


def connect(graph, arms, roof, g, score):
    """Add the arms as a unit. A mid-face junction keeps the subdivision pending."""
    current = graph
    for path in arms:
        revised = insert(current, path, roof, g, float(score))
        if revised is None:
            return None
        current = revised
    return current


def selection(graph, shape, g, bank, policy, head):
    if not active(graph, shape, g):
        return graph
    p, x, n = bank
    if not len(p):
        return graph
    old = previous(graph)
    scores = ranked(x, head, n)
    if len(old) + n != len(p):
        raise ValueError("Wrong source graph for valley bank")
    demote = {}
    for j, line in enumerate(old):
        if wings.protected(line) or line.get("source") not in (None, "pitched layout for review"):
            continue
        # Apply the less restrictive check only to speculative open layout lines.
        free = not graph.get("roofFaces") and line.get("source") == "pitched layout for review"
        if scores[n + j] < policy["reviewOpen" if free else "review"]:
            demote[line["id"]] = float(scores[n + j])
    result = graph
    if demote:
        seams = [
            {
                **v,
                "possibleKind": "valley",
                "kind": "unclassified",
                "reviewOnly": True,
                "reviewReason": "Low valley evidence on the two adjoining surfaces.",
                "outletScore": round(demote[v["id"]], 5),
            }
            for v in old
            if v["id"] in demote
        ]
        result = {
            **graph,
            "lines": [q for q in graph["lines"] if q["id"] not in demote],
            "visibleSeams": [*graph.get("visibleSeams", []), *seams],
        }
        if graph.get("roofFaces"):
            audit = graph.get("faceAudit", {})
            result["faceAudit"] = {
                **audit,
                "uncertainBoundaries": audit.get("uncertainBoundaries", 0) + len(seams),
            }
    additions = []
    uncertain = []
    for value, arms in joint_offers(p[:n], x[:n], scores[:n], head, policy["jointMinimum"]):
        from shapely.geometry import Point

        # A pair floating in the middle of a face is often a dormer or skylight.
        gaps = [shape.boundary.distance(Point(e / g)) * g for e in arms[:, 1]]
        if min(gaps) > 0.65 or max(gaps) > 1.0:
            if not uncertain and connect(result, arms, shape, g, value) is not None:
                uncertain = [
                    dict(
                        points=(v / g).round(6).tolist(),
                        kind="valley",
                        reason="Possible raised projection. Check both outlets.",
                        score=round(float(value), 5),
                    )
                    for v in arms
                ]
            continue
        continued = crest_return(arms, result, shape, g, p[:n], x[:n], scores[:n])
        revised = connect(result, continued, shape, g, value) if continued is not None else None
        count = 4
        if revised is None:
            revised = connect(result, arms, shape, g, value)
            count = 2
        if revised is None:
            continue
        for line in revised["lines"][-count:]:
            line["source"] = "photographed valley"
            additions.append(
                dict(
                    id=line["id"],
                    kind="photographed valley",
                    points=line["points"],
                    joint=True,
                    score=round(float(value), 5),
                )
            )
        result = revised
        break
    # A gap in junction detections can be bridged by a continuously visible
    # single run. Never apply this bonus to a joined pair: its stop is known.
    single = scores[:n].copy()
    visible = (x[:n, 4] > 0.9) & (x[:n, 5] > 1.6) & (x[:n, 14] > 0.55)
    single[visible] = 1 / (1 + (1 / single[visible] - 1) * np.exp(-head["continuation"][-1]))
    for i in np.argsort(-single, kind="stable"):
        if single[i] < policy["minimum"] or len(additions) >= 3:
            break
        if graph["roofForm"]["family"] != "pitched" or not seated(p[i], shape, result["lines"], g):
            continue
        revised = insert(result, p[i], shape, g, float(single[i]))
        if revised is None:
            continue
        line = revised["lines"][-1]
        line["source"] = "photographed valley"
        additions.append(
            dict(
                id=line["id"],
                kind="photographed valley",
                points=line["points"],
                score=round(float(single[i]), 5),
            )
        )
        result = revised
    if additions:
        uncertain = []
    if not additions and not demote and not uncertain:
        return graph
    return {
        **result,
        "interiorValleys": dict(version=VERSION, added=additions, review=demote, check=uncertain),
    }


def drawing(parent, photo, roof, g):
    from .roof_return_boundary import refine

    corrected = refine(parent, photo, first.active(roof, parent), g)
    shape = first.active(roof, corrected)
    bank = candidates(corrected, photo, shape, g)
    card, head = registered()
    return selection(corrected, shape, g, bank, card["policy"], head)


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    active_trial = include_wing_spans == "valley-outlets"
    parent = pairs.for_scene(
        root,
        scene,
        photo,
        roof,
        g,
        graph,
        include_wing_spans="valley-forks" if active_trial else include_wing_spans,
        **options,
    )
    return (
        drawing(parent, photo, roof, g) if active_trial and not options.get("lock_eave") else parent
    )
