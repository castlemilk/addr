"""Learn complete, image-supported valley cuts inside the connected roof-face drawing."""

import json
from functools import lru_cache

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import split

from . import roof_crease_roles as parent
from . import roof_segment_model as segment
from . import roof_valley_junction_cuts as junction
from . import valley_return_detector as returns

VERSION = "valley-face-cuts-v39"
CARD = parent.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
DIGEST = parent.DIGEST


def similar(p, q, g, max_gap):
    a, share, other, dist = parent.joined.rails(p, q, g)
    return a > 0.978 and max(share, other) > 0.59 and dist < max_gap


def occupied(p, prior, g):
    for kind, q, _ in prior:
        if kind == "valley" and similar(p, q, g, 0.85):
            if not parent.joined.intervening_crest(p, q, prior, g):
                return True
        elif kind != "valley" and similar(p, q, g, 0.32):
            return True
    return False


def rays(im, roof, g, graph, earlier, corners):
    for r in earlier["lines"]:
        if r["kind"] == "valley":
            yield np.asarray(r["points"], float), 0
    optical = returns.propose(im, roof, g, earlier)
    for r in sorted(optical, key=lambda q: -q["returnScore"])[:12]:
        yield np.asarray(r["points"], float), 1
    nodes = [
        p
        for line in [*earlier["lines"], *graph["lines"]]
        if line["kind"] in ("ridge", "hip")
        for p in line["points"]
    ]
    nodes.extend(p["point"] for p in graph["apexes"])
    nodes = np.unique(np.asarray(nodes, float).reshape(-1, 2).round(4), axis=0)
    for point, direction, _ in corners:
        for angle in (0, -15, 15):
            a = np.deg2rad(angle)
            unit = direction * np.cos(a) + np.array([-direction[1], direction[0]]) * np.sin(a)
            yield np.stack([point, point + unit * 5 / g]), 2
        delta = nodes - point
        dist = np.linalg.norm(delta, axis=1) * g
        plausible = (dist >= 0.9) & (dist <= 16) & ((delta @ direction) * g >= 0.50 * dist)
        for j in np.flatnonzero(plausible)[np.argsort(dist[plausible])[:6]]:
            yield np.stack([point, nodes[j]]), 3


def proposals(im, roof, g, graph, earlier):
    faces = {f["id"]: Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]}
    existing = [
        (r["kind"], np.asarray(r["points"], float), r.get("score", 0.5)) for r in graph["lines"]
    ]
    corners = list(returns.corners(roof, g))
    options = {}
    for r in graph["visibleSeams"]:
        p = np.asarray(r["points"], float)
        if np.linalg.norm(p[1] - p[0]) * g >= 0.85 and not occupied(p, existing, g):
            options[("seam", r["id"])] = dict(
                points=r["points"], seam=r["id"], owner=None, source=[4]
            )
    limit = np.hypot(roof.bounds[2] - roof.bounds[0], roof.bounds[3] - roof.bounds[1]) + 1.0 / g
    face_edges = {
        owner: [LineString(line["points"]) for line in graph["lines"] if owner in line["faces"]]
        for owner in faces
    }
    image_lines = junction.image_edges(im, roof, g)
    proof = junction.supports(graph, earlier, image_lines, g)
    for line in earlier["lines"]:
        if line["kind"] != "valley":
            continue
        for owner, face in faces.items():
            for p, bar, strength in junction.corners_at_endpoint(
                face, line["points"], proof, g, face_edges[owner]
            ):
                if occupied(p, existing, g):
                    continue
                key = (
                    owner,
                    "corner",
                    bar is not None,
                    *sorted(tuple(v) for v in (p * g * 15).round().astype(int)),
                )
                if key in options:
                    continue
                outlet = min(
                    (np.linalg.norm(p - c, axis=1).min() * g for c, _, _ in corners), default=100.0
                )
                q = dict(
                    points=p.tolist(),
                    source=[0],
                    owner=owner,
                    seam=None,
                    cornerAnchored=True,
                    rawConfidence=float(line.get("score", 0.5)),
                    outletMetres=float(outlet),
                    proof=strength,
                )
                if bar is not None:
                    q.update(crossbar=bar.tolist(), cornerArms=True)
                options[key] = q
    native = list(rays(im, roof, g, graph, earlier, corners))
    concave = np.asarray([p for p, _, _ in corners], float).reshape(-1, 2)
    for edge in image_lines:
        if len(concave) and np.linalg.norm(edge[:, None] - concave, axis=2).min() * g < 1.35:
            native.append((edge, 5))
    for seed, source in native:
        seed_len = np.linalg.norm(seed[1] - seed[0])
        if seed_len * g < 0.65:
            continue
        u = (seed[1] - seed[0]) / seed_len
        axis = LineString([seed[0] - u * limit, seed[1] + u * limit])
        for owner, face in faces.items():
            if face.area * g * g < 2.4:
                continue
            if source != 2:
                for p, bar, strength in junction.candidate(face, seed, proof, g, limit):
                    if occupied(p, existing, g):
                        continue
                    tips = np.concatenate([p[:1], bar])
                    if any(
                        edge.distance(Point(tip)) * g < 0.025
                        and min(edge.project(Point(tip)), edge.length - edge.project(Point(tip)))
                        * g
                        > 0.035
                        for edge in face_edges[owner]
                        for tip in tips
                    ):
                        continue
                    key = (
                        owner,
                        "junction",
                        *sorted(tuple(v) for v in (p * g * 12).round().astype(int)),
                    )
                    if key in options and options[key]["proof"][0] >= strength[0]:
                        continue
                    options[key] = dict(
                        points=p.tolist(),
                        seam=None,
                        owner=owner,
                        source=[source],
                        crossbar=bar.tolist(),
                        proof=strength,
                    )
            for part in segment.pieces(face.intersection(axis)):
                p = np.array([part.coords[0], part.coords[-1]], float)
                length = np.linalg.norm(p[1] - p[0]) * g
                if not (1.0 <= length <= 22 and part.distance(LineString(seed)) * g < 0.05):
                    continue
                _, portion, _, _ = parent.joined.rails(p, seed, g)
                if (
                    portion < 0.38
                    or face.boundary.distance(part.interpolate(0.5, normalized=True)) * g < 0.29
                ):
                    continue
                if source in (2, 3) and min(np.linalg.norm(p - seed[0], axis=1)) * g > 0.25:
                    continue
                if occupied(p, existing, g):
                    continue
                # A new face cannot divide a published ridge or hip into two separate predictions.
                if any(
                    edge.distance(Point(tip)) * g < 0.025
                    and min(edge.project(Point(tip)), edge.length - edge.project(Point(tip))) * g
                    > 0.035
                    for edge in face_edges[owner]
                    for tip in p
                ):
                    continue
                key = (owner, *sorted(tuple(v) for v in (p * g * 20).round().astype(int)))
                if key in options:
                    if source not in options[key]["source"]:
                        options[key]["source"].append(source)
                else:
                    options[key] = dict(points=p.tolist(), seam=None, owner=owner, source=[source])
    return list(options.values()), corners


def photo_profile(im, points, g):
    origin = np.floor(points.min(axis=(0, 1)) - 1 / g - 2).astype(int)
    far = np.ceil(points.max(axis=(0, 1)) + 1 / g + 2).astype(int)
    grey = np.asarray(im.crop((*origin, *far)).convert("L"), np.float32) / 255
    points = points - origin
    chord = points[:, 1] - points[:, 0]
    unit = chord / np.maximum(1e-8, np.linalg.norm(chord, axis=1)[:, None])
    normal = np.stack([-unit[:, 1], unit[:, 0]], axis=1)
    mid = points[:, :1] + np.linspace(0.08, 0.92, 13)[None, :, None] * chord[:, None]
    profile = []
    for w in (0.19, 0.46, 0.91):
        sides = []
        for sign in (-1, 1):
            pos = mid + sign * w / g * normal[:, None]
            sides.append(
                cv2.remap(
                    grey,
                    pos[:, :, 0].astype(np.float32),
                    pos[:, :, 1].astype(np.float32),
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            )
        diff = sides[0] - sides[1]
        profile += [
            np.abs(diff).mean(1),
            np.abs(diff.mean(1)),
            diff.std(1),
            np.minimum(sides[0].std(1), sides[1].std(1)),
        ]
    return np.stack(profile, axis=1)


def attributes(im, roof, g, field, graph, earlier, opts, corners):
    if not opts:
        return np.empty((0, 0), np.float32)
    crests = np.asarray(
        [p for r in graph["lines"] if r["kind"] in ("ridge", "hip") for p in r["points"]], float
    ).reshape(-1, 2)
    outlets = np.asarray([c[0] for c in corners], float).reshape(-1, 2)
    eaves = roof.boundary
    parent_valleys = [
        np.asarray(r["points"], float) for r in earlier["lines"] if r["kind"] == "valley"
    ]
    confidence = [r.get("score", 0.5) for r in earlier["lines"] if r["kind"] == "valley"]
    areas = {f["id"]: f["areaM2"] for f in graph["roofFaces"]}

    def closest(points, anchors):
        return np.min(np.linalg.norm(points[:, None] - anchors, axis=2), axis=1, initial=25 / g) * g

    x = []
    for q in opts:
        p = np.asarray(q["points"])
        ends = np.sort([eaves.distance(Point(t)) * g for t in p])
        axis = [parent.joined.rails(p, r, g) for r in parent_valleys]
        support = max(
            (min(a, b) * align**18 * np.exp(-(gap**2) / 0.32) for align, a, b, gap in axis),
            default=0.0,
        )
        endpoint_error = min(
            (
                min(np.linalg.norm(p - r, axis=1).max(), np.linalg.norm(p - r[::-1], axis=1).max())
                * g
                for r in parent_valleys
            ),
            default=25.0,
        )
        x.append(
            [
                *segment.evidence(p, field, g, earlier["lines"]),
                *ends,
                *sorted(closest(p, outlets)),
                *sorted(closest(p, crests)),
                support,
                max(
                    (
                        score * min(a, b) * align**18 * np.exp(-(gap**2) / 0.32)
                        for (align, a, b, gap), score in zip(axis, confidence, strict=True)
                    ),
                    default=0.0,
                ),
                min(25.0, endpoint_error),
                np.log1p(areas.get(q["owner"], 0)),
                len(areas),
                *(i in q["source"] for i in range(6)),
                *q.get("proof", [0, 0, 0, 0]),
                float("crossbar" in q),
                float(q.get("cornerAnchored", False)),
            ]
        )
    pp = np.asarray([q["points"] for q in opts], float)
    slopes = parent.measured.height_features(
        field.maps[2] * 4, field.mask, field.local(pp), field.metres, np.ones(len(pp))
    )
    return np.nan_to_num(np.column_stack((x, photo_profile(im, pp, g), slopes))).astype(np.float32)


def family(q):
    if q.get("cornerAnchored"):
        return "corner"
    return "seam" if q["seam"] is not None else "junction" if "crossbar" in q else "span"


def select(opts, scores, rules, graph, g):
    prior = [
        (r["kind"], np.asarray(r["points"], float), r.get("score", 0.5)) for r in graph["lines"]
    ]
    chosen = []
    owners = set()
    floor = min([rules["threshold"], *rules.get("byFamily", {}).values()])
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < floor:
            break
        q = opts[i]
        p = np.asarray(q["points"])
        if scores[i] < rules.get("byFamily", {}).get(family(q), rules["threshold"]):
            continue
        if q.get("cornerAnchored") and (
            q["rawConfidence"] < rules.get("minimumSeed", 0)
            or q["outletMetres"] > rules.get("maximumOutlet", float("inf"))
        ):
            continue
        if q["owner"] in owners or occupied(p, prior, g):
            continue
        if any(
            min(np.linalg.norm(p[:, None] - np.asarray(opts[j]["points"]), axis=2).ravel()) * g
            < 0.38
            and min(
                np.linalg.norm(p - np.asarray(opts[j]["points"]), axis=1).mean(),
                np.linalg.norm(p - np.asarray(opts[j]["points"])[::-1], axis=1).mean(),
            )
            * g
            < 1.25
            for j in chosen
        ):
            continue
        if q["owner"] is not None:
            owners.add(q["owner"])
        prior.append(("valley", p, float(scores[i])))
        chosen.append(int(i))
        if len(chosen) >= rules["limit"]:
            break
    return chosen


def face_split(graph, q, g, confidence):
    owner = q["owner"]
    face = next((f for f in graph["roofFaces"] if f["id"] == owner), None)
    if face is None:
        return None
    shape = Polygon(face["ring"], face["holes"])
    p = np.asarray(q["points"], float)

    def extend(line):
        path = np.asarray(line, float).copy()
        da, db = path[1] - path[0], path[-1] - path[-2]
        path[0] -= 0.001 / g * da / max(1e-9, np.linalg.norm(da))
        path[-1] += 0.001 / g * db / max(1e-9, np.linalg.norm(db))
        return LineString(path)

    bar = np.asarray(q["crossbar"], float) if "crossbar" in q else None
    if bar is None:
        children = list(split(shape, extend(p)).geoms)
    else:
        seam = np.stack((bar[0], p[1], bar[1])) if q.get("cornerArms") else bar
        halves = list(split(shape, extend(seam)).geoms)
        if len(halves) != 2:
            return None
        children = [child for half in halves for child in split(half, extend(p)).geoms]
    count = 2 if bar is None else 3
    if len(children) != count or min(c.area * g * g for c in children) < 0.45:
        return None
    children.sort(key=lambda c: -c.area)
    names = [owner, *[owner + f"-valley-{i}" for i in range(1, count)]]
    stops = p if bar is None else np.concatenate([p, bar])
    bands = [c.boundary.buffer(0.016 / g) for c in children]

    def owned(line):
        return next((i for i, band in enumerate(bands) if band.covers(line)), None)

    def transfer(row, can_split):
        if owner not in row["faces"]:
            return [row]
        line = LineString(row["points"])
        idx = owned(line)
        spans = [(line, idx)]
        if idx is None and can_split:
            ends = [line.project(Point(t)) for t in stops if line.distance(Point(t)) * g < 0.018]
            ts = sorted(
                {0.0, line.length, *[t for t in ends if min(t, line.length - t) * g > 0.004]}
            )
            splits = [
                LineString((line.interpolate(a), line.interpolate(b)))
                for a, b in zip(ts[:-1], ts[1:], strict=True)
            ]
            spans = [(part, owned(part)) for part in splits]
        if any(i is None for _, i in spans):
            return None
        return [
            {
                **row,
                "id": row["id"] if j == 0 else row["id"] + f"-part{j + 1}",
                "points": row["points"]
                if len(spans) == 1
                else np.asarray(seg.coords).round(6).tolist(),
                "faces": [names[i] if f == owner else f for f in row["faces"]],
            }
            for j, (seg, i) in enumerate(spans)
        ]

    groups = {}
    for k in ("lines", "visibleSeams"):
        groups[k] = []
        for r in graph[k]:
            parts = transfer(r, k == "visibleSeams")
            if parts is None:
                return None
            groups[k].extend(parts)
    boundaries = [("valley", p)]
    if bar is not None:
        boundaries += [("unclassified", np.stack((t, p[1]))) for t in bar]
    for j, (kind, points) in enumerate(boundaries):
        owners = [
            name for name, band in zip(names, bands, strict=True) if band.covers(LineString(points))
        ]
        if len(owners) != 2:
            return None
        target = "lines" if kind == "valley" else "visibleSeams"
        groups[target].append(
            dict(
                id=f"valley-cut-{owner}-{j}",
                kind=kind,
                faces=owners,
                points=points.round(6).tolist(),
                score=round(float(confidence), 4) if kind == "valley" else 0.0,
            )
        )
    new_faces = [{**segment.face_data(c, i, g), "id": names[i]} for i, c in enumerate(children)]
    faces = [f for f in graph["roofFaces"] if f["id"] != owner] + new_faces
    return {**graph, **groups, "roofFaces": faces}


def apply(graph, options, scores, selected, g):
    out = {**graph}
    changed = []
    # Resolve existing uncertain boundaries before checking attachments of new cuts.
    for j in sorted(selected, key=lambda i: options[i]["seam"] is None):
        q = options[j]
        score = round(float(scores[j]), 4)
        if q["seam"] is not None:
            row = next((r for r in out["visibleSeams"] if r["id"] == q["seam"]), None)
            if row is None:
                continue
            out = {
                **out,
                "visibleSeams": [r for r in out["visibleSeams"] if r["id"] != q["seam"]],
                "lines": [*out["lines"], {**row, "kind": "valley", "score": score}],
            }
        else:
            step = face_split(out, q, g, score)
            if step is None:
                continue
            out = step
        changed.append(j)
    return {
        **out,
        "valleyFaceChanges": len(changed),
        "valleyFaceDecisions": changed,
        "faceAudit": {**out["faceAudit"], "uncertainBoundaries": len(out["visibleSeams"])},
    }


def identity():
    return dict(
        code=DIGEST(__file__),
        parent=DIGEST(parent.CARD),
        evidence=DIGEST(segment.__file__),
        returns=DIGEST(returns.__file__),
        junction=DIGEST(junction.__file__),
        weights=DIGEST(WEIGHTS),
    )


@lru_cache(maxsize=2)
def _load(raw, hashes):
    card = json.loads(raw)
    if card["version"] != VERSION or card["sha256"] != dict(hashes):
        raise ValueError("Unregistered valley cut weights or evidence")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        heads = [
            {k.split("_", 1)[1]: f[k] for k in f.files if k.startswith(name + "_")}
            for name in ("match", "endpoint")
        ]
    return card, heads


def registered():
    parent.registered()
    return _load(CARD.read_bytes(), tuple(identity().items()))


def probabilities(x, heads):
    if not len(x):
        return np.empty(0)
    match, ends = (parent.joined.plane.rank.probabilities(x, w) for w in heads)
    return match * (0.65 + 0.35 * ends)


def complete(im, roof, g, graph, earlier, field):
    card, heads = registered()
    opts, corners = proposals(im, roof, g, graph, earlier)
    x = attributes(im, roof, g, field, graph, earlier, opts, corners)
    scores = probabilities(x, heads)
    out = apply(graph, opts, scores, select(opts, scores, card["rules"], graph, g), g)
    return {
        **out,
        "version": VERSION,
        "checkpointSha256": DIGEST(CARD),
        "status": "valley face division trial",
    }


def predict(photo, roof, g):
    field = parent.joined.plane.field_model.infer(photo, roof, g)
    earlier = parent.joined.aerial.predict(photo, roof, g)
    planes = parent.joined.plane.predict(photo, roof, g, field=field)
    graph = parent.classify(
        parent.joined.choose(photo, roof, g, earlier, planes, field), roof, g, field
    )
    return complete(photo, roof, g, graph, earlier, field)
