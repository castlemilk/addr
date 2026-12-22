"""Local optical support and typed corner connections for a Vicmap-only roof drawing."""

from collections import Counter

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box

from .roof_terrace_evidence import RoofImage

VERSION = "mooroolbark-vicmap-folds-v1"
KINDS = ("ridge", "hip", "valley")


def reader(photo, roof, g):
    # Preserve real pixels on both sides of an eave when comparing it with displaced lines.
    bounds = roof.buffer(3.5 / g, join_style="mitre").intersection(box(0, 0, *photo.size))
    return RoofImage(photo, bounds.envelope, g).with_outline(roof)


def optical(view, paths):
    local = (np.asarray(paths, float) - view.origin) * view.scale
    return view.fold_features(local)


def probability(head, features):
    z = (features - head["mean"]) / head["scale"]
    scores = z @ np.asarray(head["coef"]).T + head["bias"]
    if scores.shape[1] == 1:
        p = 1 / (1 + np.exp(-np.clip(scores[:, 0], -40, 40)))
        return np.column_stack([1 - p, p])
    scores -= scores.max(axis=1, keepdims=True)
    weights = np.exp(scores)
    return weights / weights.sum(axis=1, keepdims=True)


class Corners:
    def __init__(self, roof, g):
        self.roof, self.g = roof, g
        ring = np.asarray(roof.simplify(0.19 / g, preserve_topology=True).exterior.coords[:-1])
        left, right = np.roll(ring, 1, axis=0) - ring, np.roll(ring, -1, axis=0) - ring
        le, ri = np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1)
        left /= np.maximum(le[:, None], 1e-7)
        right /= np.maximum(ri[:, None], 1e-7)
        cross = left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0]
        orientation = 1 if Polygon(ring).exterior.is_ccw else -1
        convex = -cross * orientation > 0
        use = (np.abs(cross) > 0.47) & (np.minimum(le, ri) * g >= 0.72)
        d = (left + right) * np.where(convex, 1, -1)[:, None]
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-7)
        self.points, self.direction, self.convex = ring[use], d[use], convex[use]

    def descriptors(self, paths):
        n = len(paths)
        if not len(self.points):
            return np.zeros((n, 4))
        dif = paths[:, :, None] - self.points[None, None, :]
        dist = np.linalg.norm(dif, axis=3)
        nearest = dist.reshape(n, -1).argmin(axis=1)
        end, index = np.divmod(nearest, len(self.points))
        ix = np.arange(n)
        d = paths[ix, 1 - end] - paths[ix, end]
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-7)
        alignment = np.sum(d * self.direction[index], axis=1)
        attached = np.exp(-((dist[ix, end, index] * self.g / 0.60) ** 2))
        return np.column_stack(
            [
                attached,
                attached * self.convex[index],
                attached * alignment * self.convex[index],
                attached * alignment * ~self.convex[index],
            ]
        )


def fold_features(view, corners, paths, edge_head):
    paths = np.asarray(paths, dtype=float)
    profiles = optical(view, paths)
    evidence = probability(edge_head, profiles[:, 2:])[:, 1]
    d = np.asarray([corners.roof.boundary.distance(Point(p)) for p in paths.reshape(-1, 2)])
    d = np.sort(d.reshape(-1, 2) * corners.g, axis=1)
    geom = corners.descriptors(paths)
    return np.column_stack(
        [
            profiles[:, :2],
            evidence,
            geom,
            np.log1p(d),
            profiles[:, 2:12],
            evidence * geom[:, 2],
            evidence * geom[:, 3],
        ]
    )


def nodes(paths, roof, g):
    counts = Counter(tuple(np.round(p, 3)) for path in paths for p in path)
    return np.asarray(
        [p for p, n in counts.items() if n >= 2 and roof.boundary.distance(Point(p)) * g > 0.55],
        dtype=float,
    ).reshape(-1, 2)


def branches(corners, interior):
    """Only draw from a structural eave turn toward an existing interior junction."""
    g, roof = corners.g, corners.roof
    if not len(interior):
        return []
    cover = roof.buffer(0.015 / g)
    output = []
    for start, direction, is_convex in zip(
        corners.points, corners.direction, corners.convex, strict=True
    ):
        delta = interior - start
        distance = np.linalg.norm(delta, axis=1)
        cos = (delta @ direction) / np.maximum(distance, 1e-7)
        choices = np.where((cos >= 0.77) & (distance * g >= 1.65) & (distance * g <= 18))[0]
        for ix in choices[np.argsort(distance[choices])[:3]]:
            path = np.array([start, interior[ix]])
            if cover.covers(LineString(path)):
                output.append((path, "hip" if is_convex else "valley"))
    return output


def overlaps(a, b, width):
    da, db = a[-1] - a[0], b[-1] - b[0]
    if abs(da @ db) < 0.965 * np.linalg.norm(da) * np.linalg.norm(db):
        return False
    first, second = LineString(a), LineString(b)
    common = first.intersection(second.buffer(width, cap_style="flat")).length
    return common >= 0.65 * min(first.length, second.length)


def repair_endpoints(lines, roof, g, corners, view, card, parts):
    paths = np.array([[q["points"][0], q["points"][-1]] for q in lines], float)
    anchors = np.vstack([corners.points, nodes(paths, roof, g)])
    if not len(anchors):
        return lines
    counts = Counter(tuple(np.round(p, 3)) for path in paths for p in path)
    cover = roof.buffer(0.016 / g)
    repaired = []
    for i, (row, path) in enumerate(zip(lines, paths, strict=True)):
        moved = path.copy()
        for end in (0, 1):
            p, other = path[end], path[1 - end]
            if counts[tuple(np.round(p, 3))] != 1 or roof.boundary.distance(Point(p)) * g < 0.12:
                continue
            direction = p - other
            delta = anchors - p
            distance = np.linalg.norm(delta, axis=1)
            cosine = (delta @ direction) / np.maximum(distance * np.linalg.norm(direction), 1e-7)
            possible = np.where(
                (distance * g >= 0.18) & (distance * g <= 1.45) & (cosine >= 0.974)
            )[0]
            for j in possible[np.argsort(distance[possible])]:
                target = anchors[j]
                extra = LineString([p, target])
                if not cover.covers(extra) or any(
                    extra.intersection(a).length * g > 0.08 for a in parts
                ):
                    continue
                trial = moved.copy()
                trial[end] = target
                if any(
                    LineString(trial).crosses(LineString(q)) for k, q in enumerate(paths) if k != i
                ):
                    continue
                # Include the last visible portion, so a few pixels of shadow do not end the crease early.
                start = p - direction / max(np.linalg.norm(direction), 1e-7) * min(
                    1.0 / g, np.linalg.norm(direction)
                )
                evidence = optical(view, np.array([[start, target]]))[:, 2:]
                if probability(card["edge"], evidence)[0, 1] >= card["edgeThreshold"]:
                    moved[end] = target
                    break
        if not np.array_equal(path, moved):
            row = {**row, "points": moved.round(5).tolist(), "localEndpointRepair": True}
            paths[i] = moved
        repaired.append(row)
    return repaired


def remove_twins(lines, roof, g, view, corners, card):
    paths = np.asarray([[q["points"][0], q["points"][-1]] for q in lines], float)
    scores = probability(card["fold"], fold_features(view, corners, paths, card["edge"]))
    classes = card["fold"]["classes"]
    order = sorted(
        range(len(lines)), key=lambda i: scores[i, classes.index(lines[i]["kind"])], reverse=True
    )
    retained = []
    for i in order:
        path = paths[i]
        if any(
            np.linalg.norm(path[:, None] - paths[j][None, :], axis=2).min() * g < 0.24
            and overlaps(path, paths[j], 0.29 / g)
            for j in retained
        ):
            continue
        retained.append(i)
    return [lines[i] for i in sorted(retained)]


def predict(photo, roof, g, original, attachments, card):
    """Return a fold proposal layer. A single surface has no junctions to connect."""
    if card.get("version") != VERSION:
        raise ValueError("Unexpected local fold checkpoint")
    if len(original) < 2:
        return original
    view = reader(photo, roof, g)
    corners = Corners(roof, g)
    parts = [Polygon(a["ring"], a.get("holes", [])) for a in attachments if a.get("ring")]
    if card.get("repairEndpoints"):
        original = repair_endpoints(original, roof, g, corners, view, card, parts)
    if card.get("removeTwins"):
        original = remove_twins(original, roof, g, view, corners, card)
    head = card["fold"]
    paths = np.asarray([[line["points"][0], line["points"][-1]] for line in original], float)
    scores = probability(head, fold_features(view, corners, paths, card["edge"]))
    index = {k: i for i, k in enumerate(head["classes"])}
    turn = corners.descriptors(paths)
    result = []
    for i, line in enumerate(original):
        kind = line["kind"]
        expected = "hip" if turn[i, 1] > 0.5 else "valley"
        if (
            kind in ("hip", "valley")
            and kind != expected
            and max(turn[i, 2:]) > 0.82
            and scores[i, index[expected]] >= card["retypeThreshold"]
            and scores[i, index[expected]] > 2 * scores[i, index[kind]]
        ):
            line = {**line, "kind": expected, "localEdit": "eave turn and photo support"}
        result.append(line)
    if all(t > 1 for t in card["addThreshold"].values()):
        return result
    new = branches(corners, nodes(paths, roof, g))
    if not new:
        return result
    tried = np.array([p for p, _ in new])
    features = fold_features(view, corners, tried, card["edge"])
    likelihood = probability(head, features)
    scored = [(likelihood[i, index[k]], i) for i, (_, k) in enumerate(new)]
    used = list(paths)
    taken = set()
    for p, i in sorted(scored, reverse=True):
        path, kind = new[i]
        corner = tuple(path[0])
        if (
            corner in taken
            or p < card["addThreshold"][kind]
            or features[i, 2] < card["edgeThreshold"]
        ):
            continue
        line = LineString(path)
        if any(line.intersection(a).length * g > 0.15 for a in parts):
            continue
        if any(
            overlaps(path, other, 0.48 / g) or line.crosses(LineString(other)) for other in used
        ):
            continue
        result.append(
            dict(
                id="vicmap-" + str(i),
                kind=kind,
                points=path.round(4).tolist(),
                localEdit="supported eave to junction",
                probability=round(float(p), 4),
            )
        )
        taken.add(corner)
        used.append(path)
    return result
