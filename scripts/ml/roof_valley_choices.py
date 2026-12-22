"""Compare competing interpretations of an observed crease before releasing a valley."""

import hashlib
import json
from functools import cache

import numpy as np

from . import roof_interior_valleys as base
from .intersecting_pitch_evidence import cross, units

VERSION = "valley-choices-v1"
MODEL = base.MODEL.with_name(VERSION)


def context(p, x):
    """Support from the rest of the roof. p contains the individual offers in metres."""
    if not len(p):
        return np.empty((0, 0), dtype="f4")
    sizes = x[:, 0]
    u = units(p[:, 1] - p[:, 0])
    # Compare the reconstructed lighting vector with confident convex hips.
    # On opposite folds the bright side switches even if both axes coincide.
    lighting = []
    for col in (39, 53, 67, 81):
        gradient = x[:, col : col + 2]
        normal = gradient[:, ::-1] * [-1, 1]
        mag = np.linalg.norm(normal, axis=1)
        for weight in (x[:, 20] * x[:, 4], x[:, 18] * x[:, 4], x[:, 4]):
            source = units(normal) * np.minimum(mag[:, None] / 25.0, 1.0) * weight[:, None]
            field = (source.sum(0) - source) / np.maximum(0.25, (weight.sum() - weight)[:, None])
            lighting.extend([(field * normal).sum(1), (field * units(normal)).sum(1)])
    # Nearby parallel solutions often agree on the crease but differ in length.
    # Keep this as a feature, never draw multiple versions for the same branch.
    angle = abs(u @ u.T)
    step = p.mean(1)[None] - p.mean(1)[:, None]
    along = abs((step * u[:, None]).sum(2))
    gap = abs(cross(step, u[:, None]))
    same = (angle > 0.981) & (gap < 0.41) & (along < 0.44 * np.maximum(sizes[:, None], sizes))
    np.fill_diagonal(same, False)
    support = x[:, 4]
    peers = [
        same.sum(1),
        (same * support).sum(1),
        (same * sizes).max(1) / sizes,
        (same * support).max(1),
        (same * x[:, 5]).max(1),
        (same * (x[:, 2] < 0.35)).sum(1),
        (same * (x[:, 14] < 0.32)).sum(1),
    ]
    # Local incidence at *both* ends, including opposing and returning slopes.
    tips = p.reshape(-1, 2)
    tangents = np.stack([u, -u], 1).reshape(-1, 2)
    distance = np.sqrt(
        np.maximum(0, (tips * tips).sum(1)[:, None] + (tips * tips).sum(1) - 2 * tips @ tips.T)
    )
    cosine = tangents @ tangents.T
    taper = np.maximum(0, 1 - distance / 1.15)
    np.fill_diagonal(taper, 0)
    strength = taper * np.repeat(support, 2)
    twin = np.repeat(x[:, 1] * support, 2)
    span = np.repeat(sizes, 2)
    fan = []
    for pattern in (
        abs(cosine) < 0.22,
        cosine < -0.948,
        abs(cosine - 0.707) < 0.16,
        abs(cosine + 0.707) < 0.16,
    ):
        a = strength * pattern
        fan.extend([a.max(1), a.sum(1), (a * span).max(1), (a * twin).max(1)])
    fan.extend([(strength * (cosine > 0.98)).sum(1), (strength * (abs(cosine) < 0.94)).max(1)])
    nodes = np.column_stack(fan).reshape(len(p), 2, -1)
    norm = np.percentile(sizes, 85)
    return np.column_stack(
        [
            x,
            *lighting,
            *peers,
            nodes.min(1),
            nodes.max(1),
            sizes / norm,
            sizes / (sizes.max() + 0.01),
            x[:, 2] / sizes,
            x[:, 3] / sizes,
            x[:, 3] / (x[:, 7] + 0.01),
            x[:, 4] * sizes,
            x[:, 2] + x[:, 3] - sizes,
            x[:, 10] / sizes,
            x[:, 12] / sizes,
        ]
    ).astype("f4")


@cache
def registered():
    card = json.loads(MODEL.with_suffix(".json").read_text())
    file = MODEL.with_suffix(".npz")
    if (
        card["version"] != VERSION
        or hashlib.sha256(file.read_bytes()).hexdigest() != card["sha256"]
    ):
        raise ValueError("Unregistered valley choice weights")
    with np.load(file, allow_pickle=False) as a:
        return card, dict(a)


def scores(bank, head):
    p, x, n = bank
    if not len(p):
        return np.empty((0, 2))
    old = base.ranked(x, base.registered()[1], n)
    new = np.zeros(len(p))
    if n:
        new[:n] = 1 / (1 + np.exp(-base.logits(context(p[:n], x[:n]), head)))
    return np.column_stack([old, new])


def end_features(x):
    """Features for deciding between alternative stops along the same line."""
    return np.column_stack(
        [
            np.log1p(x[:, 0]),
            x[:, 1],
            np.exp(-2 * x[:, 2]),
            x[:, 2] < 0.12,
            np.exp(-x[:, 3]),
            x[:, 4],
            np.log1p(x[:, 5]),
            x[:, 4] * x[:, 0],
            x[:, 8],
            x[:, 9],
            x[:, 18],
            x[:, 20],
            np.exp(-x[:, 14]),
            np.exp(-x[:, 21]),
            x[:, 15],
            x[:, 22],
            x[:, 16],
            x[:, 23],
        ]
    )


def alternatives(bank, confidence, policy, graph, g):
    """Compare variants on the same ray, then rank their *legal* endpoints."""
    p, x, n = bank
    if not n:
        return
    old, new = confidence[:n].T
    size, diag, low, high, support, total = x[:n, :6].T
    node, other = x[:n, 14], x[:n, 21]
    # Two junctions inside the outline, an outlet into a return, or the
    # uninterrupted diagonal across a long slope. An unconnected shadow
    # or a short cut across a dormer should not create a channel.
    inner = (other < 0.50) & (low > 0.45) & (total > 1.0)
    drain = (low < 0.45) & (node < 0.60) & (high > 1.3)
    long = (low < 0.4) & (size > 5) & (support > 0.65) & (total > 1.5) & (high > 2.1)
    # Check a candidate that just overshoots an actual ridge against
    # that stop *before* discarding its endpoint. Never cut a through-line.
    seated = np.zeros(n, dtype=bool)
    if graph.get("roofFaces"):
        from shapely.geometry import LineString, Point

        ridges = [LineString(q["points"]) for q in graph["lines"] if q["kind"] == "ridge"]
        for i in np.flatnonzero(
            (inner | drain) & (old > 0.20) & (new > 0.20) & (diag > 0.89) & (support > 0.48)
        ):
            clipped = clip_to_face(p[i], graph, g)
            if clipped is None or np.linalg.norm(p[i] - clipped) < 0.07:
                continue
            seated[i] = any(
                Point(t / g).distance(line) * g < 0.05 for t in clipped for line in ridges
            )
    anchored = (x[:n, 18] > 0.62) & (low < 0.2) & (high > 1.3)
    # Unanchored runs need either a second visible endpoint or strong,
    # repeated seam evidence across the slope.
    visible = (support > 0.85) & (total > 2.0) & (size > 5)
    valid = (
        (
            (inner & (low > 1.0))
            | (drain & (anchored | ((new > 0.65) & (old > 0.60) & (other < 1.75)) | (old > 0.72)))
            | (long & visible)
            | seated
        )
        & ((size >= policy["minSpan"]) | (seated & (size >= 3.0)))
        & ((diag > 0.91) | (seated & (diag > 0.89)))
        & ((x[:n, 8] < policy["rimContrast"]) | ((old > 0.85) & (new > 0.75) & (x[:n, 8] < 0)))
        & (support > 0.28)
        & (total > 0.55)
        & (x[:n, 20] < 0.36)
    )
    score = policy["context"] * new + (1 - policy["context"]) * old
    strength = (
        score
        + policy["visible"] * np.clip(total - 0.9, 0, 1.3)
        + policy["return"] * anchored
        + policy["junction"] * seated
    )
    endpoints = end_features(x[:n]) @ policy["endWeights"]
    order = np.argsort(-strength, kind="stable")
    for i in order:
        if strength[i] < policy["minimum"]:
            break
        if not valid[i] or min(old[i], new[i]) < policy["corroboration"]:
            continue
        # Eave and peak can be on two versions of the same photographed edge.
        peers = base.pairs.folds.same_branch(p[i], p[:n], tolerance=0.34)
        peers &= (size > size[i] * 0.77) & (size < size[i] * 1.28)
        siblings = np.flatnonzero(peers & (strength > strength[i] - 0.22) & (support > 0.25))
        if len(siblings) < 2:
            continue
        # For an arm clipped to a ridge, try the better-scoring eave
        # variant on that same ray before accepting an internal fragment.
        if seated[i] and low[i] > 0.45:
            matches = base.pairs.folds.same_branch(p[i], p[:n], tolerance=0.25)
            full = (
                matches
                & seated
                & (low < 0.12)
                & (size > size[i])
                & (size < 1.65 * size[i])
                & (endpoints > endpoints[i])
            )
            a = clip_to_face(p[i], graph, g)
            for j in np.argsort(-endpoints, kind="stable"):
                if not full[j]:
                    continue
                b = clip_to_face(p[j], graph, g)
                if np.min(np.linalg.norm(a[:, None] - b, axis=2)) < 0.26:
                    yield j, float(strength[i]), np.union1d(siblings, [j])
        yield i, float(strength[i]), siblings


def clip_to_face(path, graph, g):
    """Keep an observed arm up to the first face boundary, never continue across it."""
    from shapely.geometry import LineString, Polygon

    if not graph.get("roofFaces"):
        return path
    arm = LineString(path / g)
    allowed = min(0.94, 0.19 * arm.length * g)
    for cell in graph["roofFaces"]:
        face = Polygon(cell["ring"], cell.get("holes", []))
        if not face.is_valid:
            continue
        hit = face.intersection(arm)
        if hit.geom_type != "LineString" or hit.is_empty or (arm.length - hit.length) * g > allowed:
            continue
        if face.boundary.distance(hit.interpolate(0.5, normalized=True)) * g < 0.17:
            continue
        return np.asarray(hit.coords)[[0, -1]] * g
    return None


def attach(graph, path, shape, g, value):
    clipped = clip_to_face(path, graph, g)
    if clipped is None:
        return None
    # Short untyped face boundaries can run along the end of a valley.
    # They retain their topology. A coincident, full-length edge or crossing
    # remains an exclusion even if its role is unknown.
    seams = graph.get("visibleSeams", [])
    keep = []
    for q in seams:
        if q.get("faces") and q["kind"] == "unclassified" and not base.wings.protected(q):
            seg = np.array(q["points"])[[0, -1]] * g
            if (
                np.linalg.norm(seg[1] - seg[0])
                < (0.75 if value > 0.85 and q.get("score") == 0 else 0.62)
                * np.linalg.norm(clipped[1] - clipped[0])
                and not base.pairs.folds.conflicts(clipped / g, [q], g)
                and not base.pairs.folds.same_branch(clipped, [seg], tolerance=0.15).any()
            ):
                continue
        keep.append(q)
    trial = base.insert({**graph, "visibleSeams": keep}, clipped, shape, g, value)
    if trial is None:
        return None
    return {**trial, "visibleSeams": seams}


def realign(graph, path, shape, g, value, old_info, policy):
    """Replace a weak open wing estimate once, only between the same two stops."""
    if graph.get("roofFaces") or value < policy["refit"]:
        return None
    from shapely.geometry import LineString, Point

    for v in base.previous(graph):
        if v.get("source") != "aerial wing valley" or v.get("faces") or base.wings.protected(v):
            continue
        if v["id"] not in old_info:
            continue
        score, edge = old_info[v["id"]]
        if score > 0.40 or edge > 0.42:
            continue
        prior = np.array(v["points"]) * g
        if min(np.linalg.norm(prior - t, axis=1).max() for t in (path, path[::-1])) > 0.55:
            continue
        others = [q for q in graph["lines"] if q is not v]
        # Keep connected endpoints and actually meet a nearby crest.
        crests = [np.asarray(q["points"])[[0, -1]] * g for q in others if q["kind"] == "ridge"]
        if not crests:
            continue
        nodes = np.vstack(crests)
        dist = np.linalg.norm(path[:, None] - nodes, axis=2)
        i, j = np.unravel_index(dist.argmin(), dist.shape)
        if dist[i, j] > 0.34 or shape.boundary.distance(Point(path[1 - i] / g)) * g > 0.13:
            continue
        if any(
            LineString(q["points"]).distance(Point(pt / g)) * g < 0.06
            for q in others
            for pt in prior
        ):
            continue
        revised = path.copy()
        revised[i] = nodes[j]
        trial = attach({**graph, "lines": others}, revised, shape, g, value)
        if trial is not None:
            return trial, v["id"]
    return None


def apply(graph, shape, g, bank, confidence, previous, policy):
    p, x, n = bank
    if (
        not len(p)
        or graph.get("valleyChoices")
        or not base.active({**graph, "interiorValleys": None}, shape, g)
    ):
        return graph
    if len(previous) + n != len(p):
        raise ValueError("Unexpected source valleys")
    info = {v["id"]: (float(confidence[i, 0]), float(x[i, 4])) for i, v in enumerate(previous, n)}
    # Avoid stripping an occluded valley when two independent cross-sections
    # support the same two surfaces even though the line detector broke up.
    contrast = {
        v["id"]
        for j, v in enumerate(previous, n)
        if min(x[j, 27], x[j, 41]) >= policy["contrast"] and x[j, 39:41] @ x[j, 53:55] > 0
    }
    reject = {}
    for v in base.previous(graph):
        if v.get("source") != "pitched layout for review" or base.wings.protected(v):
            continue
        score, support = info.get(v["id"], (1.0, 1.0))
        if score < policy["review"] and support < policy["weak"] and v["id"] not in contrast:
            reject[v["id"]] = round(score, 5)
    result = graph
    additions = []
    for i, value, siblings in alternatives(bank, confidence, policy, graph, g):
        replace = None
        trial = None
        # Mixed roofs need an existing channel to adjust. Do not extend a
        # pitched layout across an unclassified patio or a flat terrace.
        if graph["roofForm"]["family"] == "pitched":
            trial = attach(graph, p[i], shape, g, value)
        if trial is None:
            retry = realign(graph, p[i], shape, g, value, info, policy)
            if retry is None:
                continue
            trial, replace = retry
        added = {**trial["lines"][-1], "source": "photographed valley"}
        # A newly seated valley can supersede a weak, offset wing label.
        # Retain its underlying face boundary for review, never a double line.
        for v in base.previous(graph):
            if (
                v.get("source") != "aerial wing valley"
                or not v.get("faces")
                or base.wings.protected(v)
            ):
                continue
            score, support = info.get(v["id"], (1.0, 1.0))
            if (
                value > 0.85
                and score < 0.10
                and support < 0.1
                and base.pairs.folds.same_branch(
                    np.array(added["points"]) * g, [np.array(v["points"]) * g], tolerance=1.15
                ).any()
            ):
                reject[v["id"]] = round(score, 5)
        result = {**trial, "lines": [*trial["lines"][:-1], added]}
        additions.append(
            dict(
                id=added["id"],
                kind="photographed valley",
                points=added["points"],
                replaces=replace,
                confidence=round(value, 5),
                variants=len(siblings),
            )
        )
        break
    if not additions and not reject:
        return graph
    if reject:
        seams = [
            {
                **q,
                "kind": "unclassified",
                "possibleKind": "valley",
                "reviewOnly": True,
                "reviewReason": "Weak crease on a speculative pitched layout.",
            }
            for q in result["lines"]
            if q["id"] in reject
        ]
        result = {
            **result,
            "lines": [q for q in result["lines"] if q["id"] not in reject],
            "visibleSeams": [*result.get("visibleSeams", []), *seams],
        }
        if result.get("roofFaces"):
            audit = result.get("faceAudit", {})
            result["faceAudit"] = {
                **audit,
                "uncertainBoundaries": audit.get("uncertainBoundaries", 0) + len(seams),
            }
    return {**result, "valleyChoices": dict(version=VERSION, added=additions, review=reject)}


def drawing(parent, photo, roof, g):
    from .roof_eave_intersection import refine

    shape = base.first.active(roof, parent)
    bank = base.candidates(parent, photo, shape, g)
    config, baseline = base.registered()
    before = base.selection(parent, shape, g, bank, config["policy"], baseline)
    card, head = registered()
    after = apply(before, shape, g, bank, scores(bank, head), base.previous(parent), card["policy"])
    return refine(after, photo, shape, g)


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    from .roof_return_boundary import refine

    trial = include_wing_spans == "valley-choices"
    if not trial:
        return base.for_scene(
            root, scene, photo, roof, g, graph, include_wing_spans=include_wing_spans, **options
        )
    parent = base.pairs.for_scene(
        root, scene, photo, roof, g, graph, include_wing_spans="valley-forks", **options
    )
    if options.get("lock_eave"):
        return parent
    corrected = refine(parent, photo, base.first.active(roof, parent), g)
    return drawing(corrected, photo, roof, g)
