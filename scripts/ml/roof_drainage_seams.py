"""Identify physical drainage runs on a frozen roof outline using registered aerial observations."""

import hashlib
import io
import json
from functools import lru_cache

import cv2
import numpy as np
from shapely.affinity import affine_transform, translate
from shapely.geometry import LineString, Point, Polygon

from . import small_roof_elbows as forest
from . import stepped_roof

VERSION = "roof-drainage-seams-v3"
WEIGHTS = stepped_roof.WEIGHTS.with_name(VERSION + ".npz")
CARD = WEIGHTS.with_suffix(".json")


@lru_cache(maxsize=1)
def registered():
    raw = WEIGHTS.read_bytes()
    card = json.loads(CARD.read_bytes())
    if card["version"] != VERSION or hashlib.sha256(raw).hexdigest() != card["weightsSha256"]:
        raise ValueError("The drainage weights differ from their registration")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        heads = {
            s: {k.removeprefix(s + "_"): data[k] for k in data.files if k.startswith(s + "_")}
            for s in ("step", "valley", "drawing")
        }
    return heads, card


def optical(images, roof, g, paths):
    """Sample shading inside each face and differential motion across the two dated aerials."""
    if len(paths) == 0:
        return np.empty((0, 0))
    paths = np.array(paths, float, copy=True)
    flip = (paths[:, 0, 0] > paths[:, 1, 0]) | (
        (paths[:, 0, 0] == paths[:, 1, 0]) & (paths[:, 0, 1] > paths[:, 1, 1])
    )
    paths[flip] = paths[flip, ::-1]
    lo = np.maximum([0, 0], np.floor(np.array(roof.bounds[:2]) - 2.7 / g).astype(int))
    hi = np.minimum(images[0].size, np.ceil(np.array(roof.bounds[2:]) + 2.7 / g).astype(int))
    if np.any(hi <= lo):
        raise ValueError("The observed crop does not contain the roof")
    roof = translate(roof, -lo[0], -lo[1])
    pts = paths - lo
    delta = pts[:, 1] - pts[:, 0]
    norm = np.linalg.norm(delta, axis=1).clip(0.001)
    normal = delta[:, ::-1] * [-1, 1] / norm[:, None]
    station = pts[:, :1] + np.linspace(0.18, 0.82, 9)[None, :, None] * delta[:, None]
    ring = np.array(roof.simplify(0.16 / g).exterior.coords)
    side = np.diff(ring, axis=0)
    lens = np.linalg.norm(side, axis=1).clip(0.001)
    outward = side[:, ::-1] * [1, -1] / lens[:, None] * (1 if roof.exterior.is_ccw else -1)
    mid = ring[:-1, None] + np.linspace(0.18, 0.82, 7)[None, :, None] * side[:, None]
    features = []
    gray = []
    for image in images:
        crop = image.crop((*lo, *hi))
        obs = stepped_roof.observation(crop, roof, g)
        lab = obs["lab"]
        form = stepped_roof.seam_features(obs, pts)
        # Estimate the shadow direction at this building from its perimeter. Confidence
        # goes to zero when dark eaves occur evenly on opposite sides.
        interior = stepped_roof.sample(lab, mid - outward[:, None] * 0.65 / g)[:, :, 0]
        exterior = stepped_roof.sample(lab, mid + outward[:, None] * 0.75 / g)[:, :, 0]
        dark = np.clip(np.median(interior - exterior, axis=1), 0, 75) * lens
        direction = (outward * dark[:, None]).sum(axis=0) / max(1.0, dark.sum())
        cols = [form]
        for width in (0.35, 0.8, 1.45):
            a = stepped_roof.sample(lab, station + width * normal[:, None] / g)
            b = stepped_roof.sample(lab, station - width * normal[:, None] / g)
            d = np.median(a - b, axis=1)
            cols.extend(
                [(d[:, 0] * (normal @ direction))[:, None], np.linalg.norm(d, axis=1)[:, None]]
            )
        features.append(np.column_stack(cols))
        gray.append(
            cv2.createCLAHE(2.0, (6, 6)).apply(
                cv2.cvtColor(np.asarray(crop.convert("RGB")), cv2.COLOR_RGB2GRAY)
            )
        )
    basic = np.mean(features, axis=0)
    # Strong parallax differences are informative only when local texture registers in
    # both directions. The single-observation path has an explicit availability feature.
    motion = np.zeros((len(pts), 12), np.float32)
    if len(gray) > 1:
        flows = []
        for a, b in ((gray[0], gray[1]), (gray[1], gray[0])):
            flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 13, 3, 5, 1.1, 0)
            flows.append(np.dstack((flow, np.zeros_like(flow[:, :, 0]))))
        offsets = np.array([-0.95, -0.48, 0.48, 0.95])
        at = station[:, :, None] + normal[:, None, None] * offsets[None, None, :, None] / g
        forward = stepped_roof.sample(flows[0], at)[..., :2]
        reverse = stepped_roof.sample(flows[1], at + forward)[..., :2]
        residual = np.linalg.norm(forward + reverse, axis=-1) * g
        good = residual.max(axis=2) < 0.32
        near = (forward[:, :, 2] - forward[:, :, 1]) * g
        far = (forward[:, :, 3] - forward[:, :, 0]) * g
        adjacent = (forward[:, :, 0] - forward[:, :, 1]) * g
        col = [np.ones(len(pts)), good.mean(axis=1), np.median(residual, axis=(1, 2))]
        for d in (near, far, adjacent):
            length = np.linalg.norm(d, axis=-1)
            col.extend(
                [
                    np.median(length, axis=1),
                    np.quantile(length, 0.8, axis=1),
                    np.linalg.norm(np.median(d, axis=1), axis=1),
                ]
            )
        motion = np.column_stack(col)
    # Differences use brightness-order-invariant features from the same locations in both photos.
    difference = np.abs(features[0] - features[-1])
    contrast = np.column_stack([np.mean(difference[:, 1:-6], axis=1), difference[:, -6:]])
    return np.column_stack([basic, contrast, motion]).astype(np.float32)


def candidates(graph, g):
    rows = [
        *[(q, True) for q in graph["lines"] if q["kind"] == "valley"],
        *[(q, False) for q in graph.get("visibleSeams", []) if q.get("kind") == "unclassified"],
    ]
    out = []
    for q, active in rows:
        if len(q["points"]) != 2 or len(q.get("faces", [])) != 2 or q.get("faceSpans"):
            continue
        if np.linalg.norm(np.subtract(*q["points"])) * g < 0.55:
            continue
        out.append((q, active))
    return out


def geometry(roof, g, graph, rows):
    """Image-inferred face slopes, outlet corners and neighbouring branches for each candidate."""
    faces = {q["id"]: q for q in graph["roofFaces"]}
    footprint = roof.simplify(0.16 / g)
    coords = np.asarray(footprint.exterior.coords[:-1])
    in_edge = coords - np.roll(coords, 1, axis=0)
    out_edge = np.roll(coords, -1, axis=0) - coords
    turns = (in_edge[:, 0] * out_edge[:, 1] - in_edge[:, 1] * out_edge[:, 0]) * (
        1 if footprint.exterior.is_ccw else -1
    )
    angles = np.arctan2(turns, (in_edge * out_edge).sum(axis=1))
    concave = coords[angles < -np.deg2rad(30)]
    convex = coords[angles > np.deg2rad(30)]
    area = roof.area * g * g
    arr = []
    pts = np.array([q["points"] for q, _ in rows])
    vec = pts[:, 1] - pts[:, 0]
    lengths = np.linalg.norm(vec, axis=1).clip(0.001)
    unit = vec / lengths[:, None]
    for k, (q, active) in enumerate(rows):
        line = pts[k]
        middle = line.mean(axis=0)

        def near(corners, line=line):
            if not len(corners):
                return [12.0, 12.0]
            d = (np.linalg.norm(line[:, None] - corners, axis=2) * g).min(axis=1)
            return sorted(np.minimum(d, 12))

        heights = []
        across = []
        along = []
        widths = []
        areas = []
        slopes = []
        for fid in q["faces"]:
            face = faces.get(fid, {})
            gradient = np.asarray(face.get("planeGradient", [0.0, 0.0]))
            ref = np.asarray(face.get("heightReferencePixel", middle))
            normal = unit[k, ::-1] * [-1, 1]
            if face.get("ring"):
                pt = np.array(
                    Polygon(face["ring"], face.get("holes", [])).representative_point().coords[0]
                )
                normal *= 1 if normal @ (pt - middle) >= 0 else -1
            # The parent surface fit uses metres along the two source-pixel axes.
            grad = gradient
            heights.append(face.get("relativeHeightM", 0.0) + np.dot((middle - ref) * g, grad))
            across.append(float(normal @ grad))
            along.append(float(unit[k] @ grad))
            a = face.get("areaM2", 0.0)
            widths.append(a / max(0.5, lengths[k] * g))
            areas.append(a / max(1.0, area))
            slopes.append(face.get("slopeDeg", 0.0))
        other = np.arange(len(pts)) != k
        ends = np.linalg.norm(line[:, None, None] - pts[None], axis=3) * g
        touch = ends.min(axis=(0, 2)) <= 0.04
        direction = np.abs(unit @ unit[k])
        neighbors = other & touch
        similar = neighbors & (direction > np.cos(np.deg2rad(17)))
        exterior = sorted(roof.boundary.distance(Point(p)) * g for p in line)
        arr.append(
            [
                int(active),
                q.get("score", 0),
                int(bool(q.get("stepAssessment"))),
                lengths[k] * g,
                min(lengths[k] * g / np.sqrt(area), 2),
                *exterior,
                *near(concave),
                *near(convex),
                *sorted(areas),
                *sorted(widths),
                *sorted(slopes),
                *sorted(across),
                abs(heights[1] - heights[0]),
                abs(along[0] - along[1]),
                len(concave),
                len(graph["roofFaces"]),
                int(neighbors.sum()),
                int(similar.sum()),
                sum(active2 for (_, active2), ok in zip(rows, similar, strict=True) if ok),
            ]
        )
    return np.asarray(arr, np.float32)


def features(image, roof, g, graph, *, views=(), factor=1.0, origin=(0.0, 0.0)):
    rows = candidates(graph, g)
    if not rows:
        return rows, None, None
    pts = (np.array([q["points"] for q, _ in rows]) - origin) * factor
    eave = affine_transform(roof, [factor, 0, 0, factor, -origin[0] * factor, -origin[1] * factor])
    x = optical((image, *views), eave, g / factor, pts)
    return rows, x, geometry(roof, g, graph, rows)


def connections(segments, g):
    """Index endpoints at existing graph junctions. A close parallel edge in free space is separate."""
    by_vertex = {}
    for i, line in enumerate(segments):
        for j, p in enumerate(line["points"]):
            key = tuple(np.round(np.array(p) * g, 3))
            by_vertex.setdefault(key, []).append((i, j))
    return by_vertex


def assemble(graph, roof, g, merit):
    """Consolidate duplicate branches and straight face-to-face runs on the same channel."""
    rows = [
        q
        for q in graph["lines"]
        if q["kind"] == "valley" and len(q["points"]) == 2 and not q.get("faceSpans")
    ]
    if len(rows) < 2:
        return graph
    pts = np.array([line["points"] for line in rows]) * g
    delta = pts[:, 1] - pts[:, 0]
    length = np.linalg.norm(delta, axis=1).clip(0.0001)
    unit = delta / length[:, None]
    nodes = connections(rows, g)
    duplicates = []
    for incident in nodes.values():
        for index, (i, si) in enumerate(incident):
            di = unit[i] * (1 if si == 0 else -1)
            for j, sj in incident[index + 1 :]:
                dj = unit[j] * (1 if sj == 0 else -1)
                if i == j or di @ dj < np.cos(np.deg2rad(12)):
                    continue
                short, long = sorted((length[i], length[j]))
                if short / long < 0.70:
                    continue
                apart = short * abs(di[0] * dj[1] - di[1] * dj[0])
                if apart > min(0.66, 0.14 * short):
                    continue
                # A narrow mesh sliver can supply two edges for the same outlet.
                # Require shared incidence as well as an actual common endpoint.
                if not set(rows[i].get("faces", [])) & set(rows[j].get("faces", [])):
                    continue

                def priority(k, side, incident=incident, exclude=(i, j)):
                    d = unit[k] * (1 if side == 0 else -1)
                    alignment = max(
                        (
                            max(0.0, -float(d @ (unit[h] * (1 if end == 0 else -1))))
                            for h, end in incident
                            if h not in exclude
                        ),
                        default=0.0,
                    )
                    join = np.exp(-((np.arccos(np.clip(alignment, 0, 1)) / np.deg2rad(8)) ** 2))
                    return (
                        1.4 * join + merit.get(rows[k]["id"], 0.5) + 0.035 * min(12.0, length[k]),
                        rows[k]["id"],
                    )

                pa, pb = priority(i, si), priority(j, sj)
                winner, loser = (i, j) if pa >= pb else (j, i)
                duplicates.append((max(pa, pb), winner, loser))
    excluded = set()
    for _, a, b in sorted(duplicates, reverse=True):
        if a not in excluded:
            excluded.add(b)
    pairs = []
    for incident in nodes.values():
        for idx, (i, si) in enumerate(incident):
            if i in excluded:
                continue
            di = unit[i] * (1 if si == 0 else -1)
            for j, sj in incident[idx + 1 :]:
                if j in excluded or i == j:
                    continue
                dj = unit[j] * (1 if sj == 0 else -1)
                bend = -float(di @ dj)
                if bend < np.cos(np.deg2rad(14)):
                    continue
                endpoints = pts[[i, j], [1 - si, 1 - sj]]
                chord = endpoints[1] - endpoints[0]
                offset = pts[i, si] - endpoints[0]
                lateral = abs(chord[0] * offset[1] - chord[1] * offset[0]) / max(
                    1e-5, np.linalg.norm(chord)
                )
                if lateral <= min(0.24, max(0.16, g * 0.9)):
                    pairs.append((bend, -lateral, i, si, j, sj))
    neighbours = {}
    for _, __, i, si, j, sj in sorted(pairs, reverse=True):
        if (i, si) not in neighbours and (j, sj) not in neighbours:
            neighbours[i, si] = (j, sj)
            neighbours[j, sj] = (i, si)
    used = set()
    replace = {}
    groups = []
    terminals = sorted(
        (tuple(pts[i, s]), i, s)
        for i in range(len(rows))
        if i not in excluded
        for s in (0, 1)
        if (i, s) not in neighbours
    )
    for _, i, s in terminals:
        chain = []
        while i not in used:
            used.add(i)
            chain.append((i, s))
            nxt = neighbours.get((i, 1 - s))
            if nxt is None:
                break
            i, s = nxt
        if len(chain) < 2:
            continue
        points = np.array([pts[k, side] for k, side in chain] + [pts[i, 1 - s]])
        edge = points[-1] - points[0]
        span = np.linalg.norm(edge)
        if span <= 0.05:
            continue
        station = (points - points[0]) @ (edge / span)
        off = np.linalg.norm(points - points[0] - station[:, None] * edge / span, axis=1)
        chord = points[[0, -1]] / g
        if (
            off.max() > 0.24
            or (np.diff(station) <= 0.001).any()
            or not roof.buffer(0.0005 / g).covers(LineString(chord))
        ):
            continue
        spans = [
            {**rows[k], "points": rows[k]["points"][:: 1 if side == 0 else -1]} for k, side in chain
        ]
        ids = [v["id"] for v in spans]
        name = "drainage-run-" + "+".join(ids)
        result = dict(
            id=name, kind="valley", points=chord.tolist(), faceSpans=spans, source=VERSION
        )
        if all(set(v.get("faces", [])) == set(spans[0].get("faces", [])) for v in spans):
            result["faces"] = spans[0].get("faces", [])
        replace.update({uid: result for uid in ids})
        groups.append(ids)
    if not excluded and not groups:
        return graph
    suppressed = {rows[i]["id"] for i in excluded}
    seen = set()
    lines = []
    for line in graph["lines"]:
        if line["id"] in suppressed:
            continue
        q = replace.get(line["id"], line)
        if q["id"] not in seen:
            lines.append(q)
            seen.add(q["id"])
    audits = [
        {
            **rows[i],
            "kind": "unclassified",
            "possibleKind": "valley",
            "reviewReason": "A neighbouring edge traces the same narrow drainage run.",
            "drainageAssessment": "parallel branch",
        }
        for i in sorted(excluded)
    ]
    result = {
        **graph,
        "lines": lines,
        "visibleSeams": [*graph.get("visibleSeams", []), *audits],
        "drainageRuns": {"joined": groups, "parallelBranches": sorted(suppressed)},
    }
    if result.get("gableJunctions"):
        result["gableJunctions"] = [
            {
                **entry,
                "arms": list(
                    dict.fromkeys(
                        replace.get(a, {"id": a})["id"]
                        for a in entry["arms"]
                        if a not in suppressed
                    )
                ),
            }
            for entry in result["gableJunctions"]
        ]
    return result


def score(rows, opt, geo):
    if not rows:
        return {}
    heads, _ = registered()
    scores = np.column_stack([forest.probabilities(opt, heads[k]) for k in ("step", "valley")])
    support = forest.probabilities(np.column_stack((geo, scores)), heads["drawing"])
    return {
        q["id"]: [float(p), float(s), float(v)]
        for (q, _), p, (s, v) in zip(rows, support, scores, strict=True)
    }


def decide(graph, roof, g, scores, policy):
    """Preserve uncertain face boundaries and assign drainage only to supported traces."""
    remove = {}
    restore = {}
    for q, active in candidates(graph, g):
        uid = q["id"]
        p, s, v = scores[uid]
        is_step = s >= policy["step"] and v <= policy["stepValleyMax"]
        if active and (is_step and p < policy["stepSupportMax"] or p < policy["reject"]):
            reason = "likely raised step" if is_step else "weak drainage evidence"
            remove[uid] = {
                **q,
                "kind": "unclassified",
                "possibleKind": "valley",
                "drainageAssessment": reason,
                "reviewReason": "Aerial evidence favours a raised step."
                if is_step
                else "Check the adjoining slopes at this seam.",
            }
        if (
            not active
            and p >= policy["restore"]
            and v >= policy["valleyMin"]
            and s <= policy["maxStep"]
        ):
            if q.get("stepAssessment") == "uncertain seam" and "shared faces bend" in q.get(
                "reviewReason", ""
            ):
                continue
            restore[uid] = {
                k: z
                for k, z in q.items()
                if k not in ("possibleKind", "stepAssessment", "reviewReason")
            }
            restore[uid].update(kind="valley", source=VERSION)
    seams = [q for q in graph.get("visibleSeams", []) if q["id"] not in restore]
    out = {
        **graph,
        "lines": [q for q in graph["lines"] if q["id"] not in remove] + list(restore.values()),
        "visibleSeams": [*seams, *remove.values()],
    }
    if policy.get("assemble", True):
        out = assemble(out, roof, g, {k: v[0] for k, v in scores.items()})
    earlier = graph.get("faceAudit", {})
    if earlier or remove or restore:
        unclassified = len(out["visibleSeams"])
        status = "needs review" if unclassified else earlier.get("status", "fitted")
        out["faceAudit"] = {**earlier, "status": status, "uncertainBoundaries": unclassified}
    return {**out, "drainageReview": {"deferred": list(remove), "promoted": list(restore)}}


def predict(image, roof, g, graph, *, views=(), factor=1.0, origin=(0.0, 0.0)):
    rows, x, geo = features(image, roof, g, graph, views=views, factor=factor, origin=origin)
    _, card = registered()
    return decide(graph, roof, g, score(rows, x, geo), card["policy"])
