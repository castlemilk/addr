"""Reconstruct a planar roof subdivision from learned surface directions and crease evidence."""

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import linemerge, polygonize, unary_union

from . import roof_automatic_structure as baseline
from . import roof_face_field as field_model
from . import roof_face_layouts as layouts
from . import roof_face_network as network

VERSION = "roof-faces-v32"
CARD = field_model.WEIGHTS.with_suffix(".json")
KINDS = ("ridge", "hip", "valley")
DEFAULT = dict(
    slopeBandwidth=0.095,
    smoothness=0.013,
    minAreaM2=1.8,
    simplifyCells=1.45,
    photoSnapM=0.85,
    minFoldM=0.70,
    minFaceM2=0.85,
    joinM=1.4,
    typeMinimum=0.37,
    peakMinimum=0.34,
)


def polygons(geom):
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [p for part in getattr(geom, "geoms", ()) for p in polygons(part)]


def pieces(geom):
    if geom.geom_type == "LineString":
        return [] if geom.is_empty or geom.length < 1e-8 else [geom]
    return [a for p in getattr(geom, "geoms", ()) for a in pieces(p)]


def partition(roof, edges, g, minimum):
    # Round off tiny overlay fragments by merging into the longest neighbour.
    # This retains the exact supported outline, including inner rings.
    noded = unary_union([roof.boundary, *edges])
    faces = [p for p in polygonize(noded) if roof.covers(p.representative_point())]
    faces.sort(key=lambda p: p.area)
    i = 0
    while i < len(faces) and faces[i].area * g * g < minimum:
        p = faces[i]
        candidates = [
            (p.boundary.intersection(q.boundary).length, j) for j, q in enumerate(faces) if j != i
        ]
        if candidates:
            length, j = max(candidates)
            if length > 1e-8:
                merged = p.union(faces[j])
                if merged.geom_type == "Polygon":
                    faces[j] = merged
                    faces.pop(i)
                    faces.sort(key=lambda q: q.area)
                    i = 0
                    continue
        i += 1
    return sorted(faces, key=lambda p: (-p.area, p.centroid.x, p.centroid.y))


def fold_spans(faces, g):
    for i, face in enumerate(faces):
        for j in range(i + 1, len(faces)):
            parts = pieces(face.boundary.intersection(faces[j].boundary))
            if len(parts) > 1:
                parts = pieces(linemerge(parts))
            for line in parts:
                xy = np.asarray(line.simplify(0.025 / g).coords)
                for a, b in zip(xy[:-1], xy[1:], strict=True):
                    if np.linalg.norm(b - a) * g >= 0.025:
                        yield i, j, np.stack([a, b])


def distances(p, lines, g):
    v = lines[:, 1] - lines[:, 0]
    n = np.maximum(1e-8, np.linalg.norm(v, axis=1))
    v = v / n[:, None]
    u = network.unit(p[1] - p[0])
    length = np.linalg.norm(p[1] - p[0])
    rel = lines - p.mean(0)
    proj = rel @ u
    overlap = np.maximum(
        0, np.minimum(proj.max(1), length / 2) - np.maximum(proj.min(1), -length / 2)
    )
    sep = abs(rel.mean(1) @ [-u[1], u[0]]) * g
    return abs(v @ u), sep, overlap / np.maximum(1e-5, np.minimum(length, n))


def evidence(q, field, g, rows):
    a, b = q
    u = network.unit(b - a)
    n = np.array([-u[1], u[0]])
    points = a + np.linspace(0.13, 0.87, 9)[:, None] * (b - a)
    grad = []
    for s in (1, -1):
        side = points + s * n * max(0.85, 1.85 * field.metres) / g
        grad.append(np.array([np.median(field.at(i, side)) for i in (0, 1)]))
    inward = np.array([grad[0] @ n, -grad[1] @ n])
    along = abs(np.mean(grad, axis=0) @ u)
    heat = np.array([field.at(k, points).mean() for k in (3, 4, 5)])
    base = np.zeros(3)
    if rows:
        old = np.array([r["points"] for r in rows])
        angle, sep, overlap = distances(q, old, g)
        w = angle**30 * np.exp(-0.5 * (sep / 0.55) ** 2) * np.minimum(1, overlap / 0.8)
        for k, kind in enumerate(KINDS):
            sub = w[[r["kind"] == kind for r in rows]]
            if len(sub):
                base[k] = sub.max()
    return np.r_[
        inward.min(),
        inward.max(),
        along,
        heat,
        base,
        np.linalg.norm(b - a) * g,
        np.linalg.norm(grad[0] - grad[1]),
        field.at(2, points).mean(),
    ]


def classify(x, weights):
    if weights:
        a = (x - weights["mean"]) / weights["scale"]
        z = weights["coef"] @ a + weights["intercept"]
        p = np.exp(z - z.max())
        return p / p.sum()
    dn, up, along = x[:3]
    h, base = x[3:6], x[6:9]
    crest = max(0, -dn - up) * 1.5
    scores = (
        0.62 * h
        + 0.65 * base
        + np.array(
            [
                crest * np.exp(-along / 0.13),
                crest * (1 - np.exp(-along / 0.13)),
                max(0, dn + up) * 1.55,
            ]
        )
    )
    return np.r_[scores, 0.10] / max(0.01, scores.sum() + 0.10)


def recover_cuts(roof, edges, field, g, base, policy):
    """Connect a previously photographed crease only if it divides a face and has two supports."""
    cuts = list(edges)
    for row in sorted(base, key=lambda r: -np.linalg.norm(np.subtract(*r["points"]))):
        p = np.asarray(row["points"])
        length_m = np.linalg.norm(p[1] - p[0]) * g
        if length_m < 1.4:
            continue
        lines = np.asarray([np.asarray(e.coords)[[0, -1]] for e in cuts]).reshape(-1, 2, 2)
        if len(lines):
            angle, sep, overlap = distances(p, lines, g)
            if ((angle > 0.935) & (sep < 0.95) & (overlap > 0.33)).any():
                continue
        shape = unary_union([roof.boundary, *cuts])
        direction = network.unit(p[1] - p[0])
        tips = []
        for i, sign in ((0, -1), (1, 1)):
            v = direction * sign
            origin = p[i] - v * min(0.35, length_m * 0.15) / g
            end = p[i] + v * policy["joinM"] / g
            hit = LineString([origin, end]).intersection(shape)
            choices = [
                s
                for s in getattr(hit, "geoms", (hit,))
                if s.geom_type == "Point" and not s.is_empty
            ]
            if choices:
                dest = np.array(min(choices, key=Point(p[i]).distance).coords[0])
                tips.append(dest + v * 0.02 / g)
        if len(tips) == 2:
            line = LineString(tips)
            # Reject new creases that run through another interior face.
            inside = LineString([tips[0] + direction * 0.06 / g, tips[1] - direction * 0.06 / g])
            if inside.intersection(shape).is_empty and roof.buffer(0.05 / g).covers(line):
                cuts.append(line)
    # Several unclosed creases may make one valid partition together, even
    # though none can divide the roof on its own. Join their photographed tips
    # before polygonizing. Dangling components cannot produce a face.
    fixed = np.array([np.asarray(e.coords)[[0, -1]] for e in cuts]).reshape(-1, 2, 2)
    pending = []
    support = unary_union([roof.boundary, *cuts])
    for r in base:
        p = np.array(r["points"], dtype=float)
        if np.linalg.norm(p[1] - p[0]) * g < 1.1:
            continue
        if len(fixed):
            angle, sep, share = distances(p, fixed, g)
            if ((angle > 0.94) & (sep < 0.90) & (share > 0.42)).any():
                continue
        if (
            LineString(p).intersection(support.buffer(0.38 / g)).length
            > 0.65 * LineString(p).length
        ):
            continue
        pending.append(p)
    if pending:
        tips = np.array(pending).reshape(-1, 2)
        groups = []
        for j, pt in enumerate(tips):
            close = [
                k
                for k, grp in enumerate(groups)
                if all(i // 2 != j // 2 and np.linalg.norm(tips[i] - pt) * g < 0.68 for i in grp)
            ]
            if close:
                groups[close[0]].append(j)
            else:
                groups.append([j])
        for group in groups:
            center = tips[group].mean(0)
            if len(group) > 1:
                tips[group] = center
                continue
            i = group[0]
            u = network.unit(center - tips[i ^ 1])
            ray = LineString([center - 0.32 / g * u, center + policy["joinM"] / g * u])
            hit = ray.intersection(support)
            pts = [
                s
                for s in getattr(hit, "geoms", (hit,))
                if s.geom_type == "Point" and not s.is_empty
            ]
            if pts:
                target = np.asarray(min(pts, key=Point(center).distance).coords[0])
                tips[i] = target + 0.025 / g * u
        cuts.extend(
            LineString(p) for p in tips.reshape(-1, 2, 2) if np.linalg.norm(p[1] - p[0]) * g > 0.25
        )
    return cuts


def face_data(face, i, g):
    return dict(
        id=f"face-{i + 1}",
        ring=np.asarray(face.exterior.coords[:-1]).round(6).tolist(),
        holes=[np.asarray(r.coords[:-1]).round(6).tolist() for r in face.interiors],
        areaM2=round(face.area * g * g, 3),
    )


def candidates(field, roof, g, base, policy, photo):
    def surface(kind, edges):
        edges = recover_cuts(roof, edges, field, g, base, policy)
        faces = partition(roof, edges, g, policy["minFaceM2"])
        geometry = list(fold_spans(faces, g))
        points = np.asarray([p for _, _, p in geometry]).reshape(-1, 2, 2)
        native = photo.matches(points)
        strength = photo.support(points)
        spans = [
            (i, j, p, np.r_[evidence(p, field, g, base), native[k], strength[k]])
            for k, (i, j, p) in enumerate(geometry)
        ]
        return kind, faces, spans, layouts.features(kind, faces, spans, field, roof, g, base, photo)

    labels = field_model.dominant_slopes(field, policy)

    def edges(labels):
        runs = network.segments(network.paths(labels, field.mask), field, policy["simplifyCells"])
        return network.align(runs, field, roof, g, base, policy)

    yield surface("field", edges(labels))
    # Low pitched wings have weaker slopes but can still contain photographed creases.
    if (
        field.mask.any()
        and np.median(np.linalg.norm(field.maps[:2, field.mask], axis=0)) < 0.33
        and len(base) >= 2
    ):
        weak = field_model.dominant_slopes(
            field, {**policy, "slopeBandwidth": 0.040, "smoothness": 0.004}
        )
        if not np.array_equal(weak, labels):
            yield surface("weak", edges(weak))
    if photo.seams:
        optical = recover_cuts(
            roof, edges(labels), field, g, [*base, *photo.seams], {**policy, "joinM": 2.25}
        )
        yield surface("optical", optical)
    for name, outline_edges in layouts.wing_layouts(roof, g, photo):
        yield surface(name, outline_edges)


def peak_candidates(field, roof, g, strokes, base):
    nodes = defaultdict(list)
    for r in strokes:
        p = np.asarray(r["points"])
        for i in (0, 1):
            nodes[tuple(p[i])].append((r["kind"], p[1 - i]))
    old = np.asarray([r["point"] for r in base]).reshape(-1, 2)
    for key, ends in nodes.items():
        p = np.asarray(key)
        kinds = [k for k, _ in ends]
        if all(k not in KINDS[:2] for k in kinds):
            continue
        tangents = [network.unit(q - p) for _, q in ends]
        probes = [
            p + u * min(np.linalg.norm(q - p) * 0.7, 1.2 / g)
            for u, (_, q) in zip(tangents, ends, strict=True)
        ]
        z = field.at(2, p[None])[0] * 4
        drops = z - field.at(2, np.asarray(probes)) * 4
        nearest = np.linalg.norm(old - p, axis=1).min() * g if len(old) else 12
        x = np.r_[
            field.at(6, p[None])[0],
            z,
            drops.min(),
            drops.max(),
            np.mean(drops),
            [kinds.count(k) for k in KINDS],
            min(3, Point(p).distance(roof.boundary) * g),
            np.exp(-0.5 * (nearest / 0.7) ** 2),
            sum(k == "hip" and d > 0.04 for (k, _), d in zip(ends, drops, strict=True)),
        ]
        yield p, x


def compute(im, roof, g, base, policy, weights=None):
    weights = weights or {}
    if not roof.is_valid:
        roof = roof.buffer(0)
    if not polygons(roof) or g <= 0 or not np.isfinite(g):
        raise ValueError("A polygon and a positive ground scale are required")
    field = field_model.infer(im, roof, g)
    base_lines = [r for r in base["lines"] if r["kind"] in KINDS]
    photo = layouts.ImageEdges(im, roof, g)
    options = list(candidates(field, roof, g, base_lines, policy, photo))
    # A layout made entirely of troughs can hide the crest of a weakly
    # textured wing. Require downhill evidence on BOTH sides of an optical
    # seam before giving another layout credit for explaining that length.
    crest_lengths = []
    for _, _, spans, _ in options:
        length = sum(
            x[9]
            for _, _, _, x in spans
            if x[1] < -0.10
            and x[2] < 0.115
            and x[9] > 2.4
            and (x[15] > 1.10 or x[12] > 0.50)
            and (x[12] > 0.15 or x[3] > 0.40)
        )
        crest_lengths.append(length)
    mass = max(2, np.sqrt(roof.area) * g)
    primary = int(np.argmax([layouts.rank(v[3], weights.get("layout")) for v in options]))
    scores = np.array([layouts.rank(v[3], weights.get("layout")) for v in options])
    if crest_lengths[primary] < 0.12 * mass and max(crest_lengths) > 0.45 * mass:
        scores += 0.39 * np.minimum(1.0, np.asarray(crest_lengths) / mass)
    name, faces, features, _ = options[int(np.argmax(scores))]
    drawn, unclear = [], []
    for i, j, q, x in features:
        p = classify(x, weights.get("line"))
        kind = int(np.argmax(p[:3]))
        r = dict(
            id=f"fold-{i + 1}-{j + 1}-{len(drawn) + len(unclear) + 1}",
            points=q.round(6).tolist(),
            faces=[f"face-{i + 1}", f"face-{j + 1}"],
            score=round(float(p[kind]), 4),
        )
        # Keep a previously accepted type if the same photographed seam now
        # belongs to two closed faces. The new probability scores a different
        # question, whether both the chosen location and type are correct.
        previous = int(np.argmax(x[6:9]))
        corroborated = x[6 + previous] > 0.80 and x[9] >= policy["minFoldM"]
        # If the line is nearly level and the photographed surface descends
        # on both sides, the geometry directly supports a roof ridge.
        physical_ridge = (
            x[1] < -0.11
            and x[2] < 0.105
            and x[9] > 2.4
            and (x[15] > 1.05 or x[12] > 0.52)
            and (x[12] > 0.17 or x[3] > 0.40)
            and p[0] > 0.17
        )
        if physical_ridge and not corroborated:
            kind = 0
            p[0] = max(p[0], min(0.90, 0.5 + 0.40 * max(x[12], min(1, x[15] / 2.0))))
            r["score"] = round(float(p[0]), 4)
        if corroborated:
            kind = previous
            r["score"] = round(float(max(p[kind], x[6 + previous])), 4)
        if x[9] < policy["minFoldM"] or (
            not corroborated and not physical_ridge and p[kind] < max(policy["typeMinimum"], p[3])
        ):
            unclear.append(r)
        else:
            drawn.append({**r, "kind": KINDS[kind], "source": "sharedFaceBoundary"})
    # One physical ridge may border different face pairs on either side
    # of a T junction. Keep its point of incidence in the polygons while
    # drawing and scoring the full straight fold once.
    for older in base_lines:
        q = np.asarray(older["points"])
        if np.linalg.norm(q[1] - q[0]) * g < 0.3:
            continue
        group = [r for r in drawn + unclear if r.get("kind", older["kind"]) == older["kind"]]
        if group:
            axes = np.array([r["points"] for r in group])
            angle, separation, overlap = distances(q, axes, g)
            nearby = [
                r
                for r, ok in zip(
                    group, (angle > 0.962) & (separation < 0.67) & (overlap > 0.34), strict=True
                )
                if ok
            ]
        else:
            nearby = []
        shape = LineString(q)
        supported = unary_union([LineString(r["points"]) for r in nearby]).buffer(0.55 / g)
        if nearby and shape.intersection(supported).length >= 0.65 * shape.length:
            for r in nearby:
                if r in unclear:
                    unclear.remove(r)
                    drawn.append({**r, "kind": older["kind"], "source": "photographedFaceBoundary"})
            continue
        if nearby:
            # Avoid parallel drawings when only part of a photographed branch
            # forms a face. Keep the full measured span and flag its open end.
            for r in nearby:
                if r in drawn:
                    drawn.remove(r)
                if r in unclear:
                    unclear.remove(r)
        conflicting = [r for r in drawn if r["kind"] != older["kind"]]
        if conflicting:
            a, sep, overlap = distances(q, np.array([r["points"] for r in conflicting]), g)
            if ((a > 0.97) & (sep < 0.48) & (overlap > 0.65)).any():
                continue
        drawn.append({**older, "faces": [], "source": "photographedOpenFold"})
    peaks = []
    for p, x in peak_candidates(field, roof, g, drawn, base["apexes"]):
        w = weights.get("peak")
        if w:
            logit = float(w["coef"] @ ((x - w["mean"]) / w["scale"]) + w["intercept"])
            prob = 1 / (1 + np.exp(-np.clip(logit, -30, 30)))
        else:
            prob = (
                0.48 * x[0]
                + 0.20 * x[9]
                + 0.28 * (x[5] > 0)
                + 0.22 * (x[10] >= 2)
                - 0.12 * (x[2] < -0.18)
            )
        crest_node = x[5] == 1 and x[10] >= 1 and x[2] > -0.13 and x[0] > 0.33
        if crest_node:
            prob = max(prob, policy["peakMinimum"])
        if prob >= policy["peakMinimum"]:
            peaks.append((prob, p))
    apexes = []
    for prob, p in sorted(peaks, key=lambda r: -r[0]):
        if all(np.linalg.norm(p - r["point"]) * g > 0.65 for r in apexes):
            apexes.append(
                dict(
                    id="summit-" + str(len(apexes) + 1),
                    point=p.tolist(),
                    score=round(float(prob), 4),
                    source="sharedFaceVertex",
                )
            )
    # An established summit may sit on a fold whose second face is still
    # unresolved. Retain it once and keep its provenance visible.
    for prior in base["apexes"]:
        if all(np.linalg.norm(np.subtract(prior["point"], p["point"])) * g > 0.55 for p in apexes):
            apexes.append({**prior, "source": "photographedSummit"})
    union = unary_union(faces)
    area = roof.area
    if (
        roof.symmetric_difference(union).area / area > 1e-6
        or abs(sum(p.area for p in faces) - union.area) / area > 1e-6
    ):
        raise ValueError("The fitted faces fail exact footprint coverage or overlap checks")
    return dict(
        version=VERSION,
        lines=drawn,
        apexes=apexes,
        roofFaces=[face_data(p, i, g) for i, p in enumerate(faces)],
        visibleSeams=unclear,
        faceAudit=dict(
            coverage=round(roof.intersection(union).area / area, 6),
            uncertainBoundaries=len(unclear),
            openFolds=sum(not r["faces"] for r in drawn),
            layout=name,
            status="single_region" if len(faces) == 1 else "segmented",
        ),
    )


def unpack(vals):
    return {k: {kk: np.asarray(vv) for kk, vv in v.items()} for k, v in vals.items()}


@lru_cache(maxsize=1)
def registered(raw, model_hash, field_hash, net_hash, layouts_hash, weights_hash, old_hash):
    card = json.loads(raw)
    hashes = (model_hash, field_hash, net_hash, layouts_hash, weights_hash, old_hash)
    if (
        tuple(card[k] for k in ("decoder", "field", "network", "layouts", "weights", "parent"))
        != hashes
    ):
        raise ValueError("The face detector differs from its registered version")
    return card["policy"], unpack(card["classifiers"])


def predict(im, roof, g):
    policy, w = registered(
        CARD.read_bytes(),
        *[
            baseline.digest(p)
            for p in (
                Path(__file__),
                field_model.__file__,
                network.__file__,
                layouts.__file__,
                field_model.WEIGHTS,
                baseline.REGISTRATION,
            )
        ],
    )
    result = compute(im, roof, g, baseline.predict(im, roof, g), policy, w)
    return {**result, "checkpointSha256": baseline.digest(CARD), "status": "predicted"}
