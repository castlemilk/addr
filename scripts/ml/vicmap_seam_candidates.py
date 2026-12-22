"""Anchor optical seams to eaves and visible junctions on a roof already routed as pitched."""

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from . import vicmap_fold_support as support


def intersecting_junctions(paths, g):
    """Finite, nonparallel seams that actually meet can anchor a new interior endpoint."""
    observed = []
    for i, path in enumerate(paths):
        u = path[1] - path[0]
        rest = paths[i + 1 :]
        if not len(rest):
            continue
        v = rest[:, 1] - rest[:, 0]
        delta = rest[:, 0] - path[0]
        det = u[0] * v[:, 1] - u[1] * v[:, 0]
        valid = abs(det) > 0.40 * np.linalg.norm(u) * np.linalg.norm(v, axis=1)
        safe = np.where(valid, det, 1)
        t = (delta[:, 0] * v[:, 1] - delta[:, 1] * v[:, 0]) / safe
        s = (delta[:, 0] * u[1] - delta[:, 1] * u[0]) / safe
        pad = 0.5 / max(np.linalg.norm(u) * g, 1e-7)
        extra = 0.5 / np.maximum(np.linalg.norm(v, axis=1) * g, 1e-7)
        # At least one seam ends at the joint; printed textures crossing mid-span
        # are poor support for a crease termination.
        ends = (np.minimum(abs(t), abs(1 - t)) * np.linalg.norm(u) * g < 0.75) | (
            np.minimum(abs(s), abs(1 - s)) * np.linalg.norm(v, axis=1) * g < 0.75
        )
        ok = valid & ends & (t >= -pad) & (t <= 1 + pad) & (s >= -extra) & (s <= 1 + extra)
        observed.extend(path[0] + t[ok, None] * u)
    return np.asarray(observed).reshape(-1, 2)


def crop_paths(view, roof, g, base):
    corners = support.Corners(roof, g)
    old = np.array([[q["points"][0], q["points"][-1]] for q in base], float).reshape(-1, 2, 2)
    observed = view.segments / view.scale + view.origin
    lengths = np.linalg.norm(observed[:, 1] - observed[:, 0], axis=1) * g
    observed = observed[np.argsort(-lengths)[:55]]
    observed = observed[np.linalg.norm(observed[:, 1] - observed[:, 0], axis=1) * g >= 1.65]
    meeting = intersecting_junctions(observed, g)
    meeting = np.array(
        [
            p
            for p in meeting
            if roof.contains(Point(p)) and roof.boundary.distance(Point(p)) * g > 0.65
        ]
    ).reshape(-1, 2)
    inner = support.nodes(old, roof, g)
    anchor = np.vstack([corners.points, inner, meeting])
    family = np.repeat([0, 1, 2], [len(corners.points), len(inner), len(meeting)])
    covered = roof.buffer(0.01 / g)
    fresh, seen = [], set()
    for path in observed:
        target = []
        for end in (0, 1):
            p, other = path[end], path[1 - end]
            v = (p - other) / max(np.linalg.norm(p - other), 1e-8)
            # Find the actual eave intersection along this seam near a gable end.
            ray = LineString([p - v * 0.60 / g, p + v * 1.45 / g])
            hit = roof.boundary.intersection(ray)
            options = (
                [hit]
                if hit.geom_type == "Point"
                else [h for h in getattr(hit, "geoms", []) if h.geom_type == "Point"]
            )
            pts = np.vstack([anchor, *[np.array(h.coords[0]) for h in options]])
            types = np.r_[family, np.repeat(3, len(options))]
            off = (pts - p) * g
            parallel = off @ v
            lateral = abs(off @ (v[::-1] * [-1, 1]))
            use = (parallel >= -0.72) & (parallel <= 1.55) & (lateral <= 0.45)
            if not use.any():
                break
            cost = np.linalg.norm(off, axis=1) + lateral + np.choose(types, [0.0, 0.0, 0.21, 0.17])
            idx = np.flatnonzero(use)[cost[use].argmin()]
            target.append(pts[idx])
        if len(target) != 2:
            continue
        cand = np.array(target)
        key = tuple(sorted(tuple(np.round(p * g / 0.25).astype(int)) for p in cand))
        if (
            key in seen
            or np.linalg.norm(cand[1] - cand[0]) * g < 1.65
            or not covered.covers(LineString(cand))
        ):
            continue
        seen.add(key)
        fresh.append(cand)
    return fresh


def pool(photo, roof, g, lines, attachments, card):
    view = support.reader(photo, roof, g)
    corners = support.Corners(roof, g)
    existing = np.array([[q["points"][0], q["points"][-1]] for q in lines], float).reshape(-1, 2, 2)
    extras = crop_paths(view, roof, g, lines) if len(lines) >= 2 else []
    parts = [Polygon(a["ring"], a.get("holes", [])) for a in attachments if a.get("ring")]
    extras = [
        p for p in extras if not any(LineString(p).intersection(a).length * g > 0.1 for a in parts)
    ]
    paths = np.array([*existing, *extras], dtype=float).reshape(-1, 2, 2)
    if not len(paths):
        return paths, None
    base = support.fold_features(view, corners, paths, card["edge"])
    probs = support.probability(card["fold"], base)
    kind = np.zeros((len(paths), 4))
    for i, row in enumerate(lines):
        kind[i, support.KINDS.index(row["kind"])] = 1
    kind[len(lines) :, 3] = 1
    return paths, np.column_stack([base, probs, kind, np.full(len(paths), np.log1p(len(lines)))])


def crossing(a, b, g):
    la, lb = LineString(a), LineString(b)
    if not la.crosses(lb):
        return False
    hit = la.intersection(lb)
    if hit.geom_type == "Point":
        pt = np.asarray(hit.coords[0])
        return (
            max(np.linalg.norm(a - pt, axis=1).min(), np.linalg.norm(b - pt, axis=1).min()) * g
            > 0.08
        )
    return True


def select(lines, paths, scores, classes, g, policy):
    if not len(paths):
        return lines
    ix = {k: i for i, k in enumerate(classes)}
    out, kept = [], []
    for i, line in enumerate(lines):
        p = scores[i]
        if p[ix["none"]] >= policy["drop"]:
            continue
        k = classes[int(p.argmax())]
        if (
            k in support.KINDS
            and k != line["kind"]
            and p[ix[k]] >= policy["rename"]
            and p[ix[k]] > 2 * p[ix[line["kind"]]]
        ):
            line = {**line, "kind": k, "localEdit": "survey-calibrated crease type"}
        out.append(line)
        kept.append(paths[i])
    for i in sorted(
        range(len(lines), len(paths)), key=lambda i: float(np.max(scores[i])), reverse=True
    ):
        p = scores[i]
        k = classes[int(p.argmax())]
        if k == "none" or p[ix[k]] < policy["add"]:
            continue
        path = paths[i]
        if any(
            support.overlaps(path, other, 0.55 / g) or crossing(path, other, g) for other in kept
        ):
            continue
        out.append(
            dict(
                id="optical-" + str(i),
                kind=k,
                points=path.round(5).tolist(),
                localEdit="visible seam anchored at both ends",
                probability=round(float(p[ix[k]]), 4),
            )
        )
        kept.append(path)
    return out


def draw(photo, roof, g, base, attachments, card):
    lines = support.predict(photo, roof, g, base, attachments, card)
    paths, features = pool(photo, roof, g, lines, attachments, card)
    if features is None:
        return lines
    scores = support.probability(card["seamHead"], features)
    return select(lines, paths, scores, card["seamHead"]["classes"], g, card["seamPolicy"])
