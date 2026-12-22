"""Move linked creases together and find photographed upper eaves within a roof outline."""

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely import union_all
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import polygonize

from .roof_fold_evidence import KINDS, evaluate_head
from .roof_segment_model import face_data, fold_spans


def key(p):
    return tuple(np.round(p, 5))


def interior_moves(obs, graph, head):
    nodes = defaultdict(list)
    frozen = set()
    for q in graph["lines"]:
        if q.get("faceSpans"):
            frozen.update(key(p) for s in q["faceSpans"] for p in s["points"])
            continue
        a, b = q["points"]
        nodes[key(a)].append((q["kind"], np.array(b), q["id"]))
        nodes[key(b)].append((q["kind"], np.array(a), q["id"]))
    active = {
        pt
        for pt, v in nodes.items()
        if len(v) >= 2 and pt not in frozen and obs.roof.boundary.distance(Point(pt)) * obs.g > 0.22
    }
    groups = []
    while active:
        pt = min(active)
        active.remove(pt)
        group = {pt}
        for _, other, _ in nodes[pt]:
            op = key(other)
            if op in active and np.linalg.norm(other - pt) * obs.g < 0.34:
                group.add(op)
                active.remove(op)
        groups.append(group)
    grid = np.arange(-4, 5) * 0.18
    xx, yy = np.meshgrid(grid, grid)
    shifts = np.column_stack([xx.ravel(), yy.ravel()])
    shifts = shifts[np.linalg.norm(shifts, axis=1) <= 0.79]
    shifts = np.vstack([[0.0, 0.0], shifts[np.any(shifts != 0, axis=1)]])
    offers = []
    for group in groups:
        paths = []
        kinds = []
        for pt in sorted(group):
            for k, other, _ in nodes[pt]:
                if key(other) in group:
                    continue
                if np.linalg.norm(other - pt) * obs.g < 0.48:
                    continue
                paths.append([pt, other])
                kinds.append(KINDS.index(k))
        if len(paths) < 2:
            continue
        p = np.asarray(paths)
        d = p[:, 1] - p[:, 0]
        length = np.linalg.norm(d, axis=1)
        trial = np.broadcast_to(p, (len(shifts), *p.shape)).copy()
        trial[:, :, 0] += shifts[:, None, :] / obs.g
        v = trial[:, :, 1] - trial[:, :, 0]
        cos = np.einsum("ijk,jk->ij", v, d) / (np.maximum(np.linalg.norm(v, axis=2), 1e-8) * length)
        good = np.all(cos >= np.where(length * obs.g > 2, 0.953, 0.84), axis=1)
        if not np.any(good[1:]):
            continue
        test = trial[good]
        delta = shifts[good]
        z = evaluate_head(obs.matrix(test.reshape(-1, 2, 2)), head).reshape(len(test), len(p), 4)
        fit = 0.52 * z[:, :, 3] + 0.48 * z[:, np.arange(len(p)), kinds]
        score = np.average(
            fit - 0.80 * (1 - cos[good]), axis=1, weights=np.clip(length * obs.g, 0.8, 4)
        )
        score -= 0.043 * np.linalg.norm(delta, axis=1)
        best = int(np.argmax(score))
        if best:
            offers.append(
                (
                    float(score[best] - score[0]),
                    {pt: np.array(pt) + delta[best] / obs.g for pt in group},
                )
            )
    return offers


def eave_peak(x, depths, head):
    learned = evaluate_head(x, head).ravel()
    # An upper-to-lower step darkens consistently across both incident folds.
    contrast = x[:, 10]
    votes = x[:, 12]
    score = learned + 0.95 * contrast + 0.18 * votes - 0.055 * depths
    valid = (contrast >= 0.07) & (votes >= 0.66) & (x[:, 5] >= 0.08)
    valid[0] = True
    i0 = int(np.argmax(np.where(valid, score, -np.inf)))
    return (i0, float(score[i0] - score[0])) if i0 and score[i0] > score[0] else None


def eave_moves(obs, graph, head):
    ring = np.asarray(orient(obs.roof, sign=1).exterior.coords[:-1])
    at = defaultdict(list)
    for q in graph["lines"]:
        if q.get("faceSpans"):
            continue
        p = np.array(q["points"])
        for a, b in (p, p[::-1]):
            at[key(a)].append((q["kind"], b))
    offers = []
    for i, a in enumerate(ring):
        b = ring[(i + 1) % len(ring)]
        p = np.stack([a, b])
        d = b - a
        w = np.linalg.norm(d) * obs.g
        if not 1.25 <= w <= 14:
            continue
        pairs = [at[key(e)] for e in p]
        if any(len(z) != 1 for z in pairs):
            continue
        roles = [z[0][0] for z in pairs]
        if "valley" not in roles or "hip" not in roles:
            continue
        n = d[::-1] * [-1, 1] / np.linalg.norm(d)
        vec = np.stack([z[0][1] - e for z, e in zip(pairs, p, strict=True)])
        if np.min(vec @ n * obs.g) < 1.0:
            continue
        tangent = np.array([a - ring[i - 1], ring[(i + 2) % len(ring)] - b])
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        proj = tangent @ n
        if min(abs(proj)) < 0.76:
            continue
        step = tangent / proj[:, None]
        depths = np.r_[0.0, np.arange(0.32, 1.66, 0.10)]
        lines = p + step * depths[:, None, None] / obs.g
        x = obs.eave_features(lines, n)
        pick = eave_peak(x, depths, head)
        if pick is not None:
            i0, gain = pick
            # Intersecting the two side directions preserves the full building footprint.
            offers.append((gain, p, lines[i0], float(depths[i0])))
    return sorted(offers, key=lambda x: -x[0])


def shift_graph(base, roof, g, moves):
    if not moves:
        return base

    # Face rings often keep intermediate, collinear survey vertices that are absent
    # from the visible two-point stroke. Carry each one along its two owner faces.
    by_id = {f["id"]: f for f in base["roofFaces"]}
    propagated = dict(moves)
    for q in base["lines"]:
        for span in q.get("faceSpans") or [q]:
            line = np.asarray(span["points"])
            ka, kb = map(key, line)
            if ka not in moves and kb not in moves:
                continue
            delta = np.array([moves.get(ka, line[0]), moves.get(kb, line[1])]) - line
            vec = line[1] - line[0]
            sq = vec @ vec
            if sq < 1e-12:
                continue
            for owner in span.get("faces", []):
                f = by_id[owner]
                for ring in (f["ring"], *f["holes"]):
                    verts = np.asarray(ring)
                    t = np.clip((verts - line[0]) @ vec / sq, 0, 1)
                    near = np.linalg.norm(verts - line[0] - t[:, None] * vec, axis=1) * g < 0.008
                    for v, frac in zip(verts[near], t[near], strict=True):
                        k = key(v)
                        if k in moves:
                            continue
                        pos = v + (1 - frac) * delta[0] + frac * delta[1]
                        if k in propagated and np.linalg.norm(pos - propagated[k]) * g > 0.025:
                            return base
                        propagated[k] = pos
    moves = propagated

    def change(p):
        return moves.get(key(p), p)

    def pts(path):
        return np.asarray([change(p) for p in path]).round(6).tolist()

    def line(q):
        q = {**q, "points": pts(q["points"])}
        if q.get("faceSpans"):
            q["faceSpans"] = [{**s, "points": pts(s["points"])} for s in q["faceSpans"]]
        return q

    new = []
    shapes = []
    for f in base["roofFaces"]:
        poly = Polygon(pts(f["ring"]), [pts(h) for h in f["holes"]])
        if not poly.is_valid or poly.area * g * g < 0.002:
            return base
        new.append(
            {
                **f,
                "ring": pts(f["ring"]),
                "holes": [pts(h) for h in f["holes"]],
                "areaM2": round(poly.area * g * g, 4),
            }
        )
        shapes.append(poly)
    mesh = union_all(shapes)
    if (
        mesh.symmetric_difference(roof).area + sum(s.area for s in shapes) - mesh.area
    ) * g * g > 0.006:
        return base
    updated = {
        **base,
        "lines": [line(q) for q in base["lines"]],
        "roofFaces": new,
        "apexes": [
            {**a, "point": np.asarray(change(a["point"])).round(6).tolist()} for a in base["apexes"]
        ],
        "visibleSeams": [line(q) for q in base.get("visibleSeams", [])],
    }

    borders = {
        f["id"]: p.boundary.buffer(0.023 / g)
        for f, p in zip(updated["roofFaces"], shapes, strict=True)
    }
    for q in updated["lines"]:
        spans = q.get("faceSpans") or [q]
        for v in spans:
            path = LineString(v["points"])
            if len(set(v["faces"])) != 2 or any(
                path.intersection(borders[k]).length < 0.992 * path.length for k in v["faces"]
            ):
                return base
        if q.get("faceSpans"):
            path = LineString(q["points"])
            joined = LineString([spans[0]["points"][0], *[v["points"][1] for v in spans]])
            if path.hausdorff_distance(joined) * g > 0.001:
                return base
    return updated


def inset_graph(base, roof, g, ends, upper):
    if any(q.get("faceSpans") for q in base["lines"]):
        return base
    original = [Polygon(f["ring"], f["holes"]) for f in base["roofFaces"]]
    if len(original) > 55:
        return base
    tie = {key(a): b for a, b in zip(ends, upper, strict=True)}

    def move(p):
        return np.array([tie.get(key(v), v) for v in p]).round(6).tolist()

    upper = np.round(upper, 6)
    ends = np.round(ends, 6)
    edges = [LineString(move(p)) for _, _, p in fold_spans(original, g)]
    step = [LineString(upper), *(LineString([a, b]) for a, b in zip(ends, upper, strict=True))]
    # Snap the inset eave ends to the *exact* side of the original polygon during noding.
    # At a convex outside corner a new endpoint can be a vertex along a long straight eave.
    shell = []
    for a, b in zip(roof.exterior.coords[:-1], roof.exterior.coords[1:], strict=True):
        shell.append(a)
        seg = LineString([a, b])
        add = sorted(
            (seg.project(Point(p)), tuple(p))
            for p in upper
            if seg.distance(Point(p)) * g < 0.00001
            and min(Point(a).distance(Point(p)), Point(b).distance(Point(p))) * g > 0.01
        )
        shell.extend(p for _, p in add)
    perimeter = Polygon(shell, [list(h.coords) for h in roof.interiors])
    parts = list(polygonize(union_all([perimeter.boundary, *edges, *step])))
    parts = [p for p in parts if p.area * g * g > 0.001 and roof.covers(p.representative_point())]
    if len(parts) != len(original) + 1 or any(not p.is_valid for p in parts):
        return base
    mesh = union_all(parts)
    if (
        mesh.symmetric_difference(roof).area + sum(s.area for s in parts) - mesh.area
    ) * g * g > 0.006:
        return base
    overlap = np.array([[p.intersection(q).area for q in parts] for p in original])
    ii, jj = linear_sum_assignment(overlap, maximize=True)
    names = {int(j): base["roofFaces"][i]["id"] for i, j in zip(ii, jj, strict=True)}
    nxs = set(range(len(parts))) - set(jj)
    names[nxs.pop()] = "upper-eave-step-" + str(len(parts))
    fs = [{**face_data(p, i, g), "id": names[i]} for i, p in enumerate(parts)]
    borders = [s.boundary.buffer(0.015 / g) for s in parts]

    def owners(p):
        path = LineString(p)
        return [
            names[i]
            for i, b in enumerate(borders)
            if path.intersection(b).length >= 0.992 * path.length
        ]

    lines = []
    for q in base["lines"]:
        p = move(q["points"])
        f = owners(p)
        if len(f) != 2:
            return base
        lines.append({**q, "points": p, "faces": f})
    seams = [{**q, "points": move(q["points"])} for q in base.get("visibleSeams", [])]
    return {
        **base,
        "lines": lines,
        "roofFaces": fs,
        "visibleSeams": seams,
        "upperEave": {"points": upper.tolist(), "outerCorners": ends.tolist()},
    }


def align(base, obs, heads, rule, proposals=None):
    interior, eaves = (
        proposals
        if proposals is not None
        else (interior_moves(obs, base, heads["fold"]), eave_moves(obs, base, heads["eave"]))
    )
    moves = {}
    for gain, part in interior:
        if gain >= rule["junction"]:
            moves.update(part)
    drawn = shift_graph(base, obs.roof, obs.g, moves)
    moved = len(moves) if drawn is not base else 0
    for gain, edge, upper, _ in eaves:
        if gain < rule["eave"]:
            break
        candidate = inset_graph(drawn, obs.roof, obs.g, edge, upper)
        if candidate is not drawn:
            return candidate, moved, 1
    return drawn, moved, 0
