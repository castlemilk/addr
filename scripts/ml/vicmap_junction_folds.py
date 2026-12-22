"""Propose roof folds from the photograph, eave turns and the existing junction graph."""

import numpy as np
from shapely import covers, distance, linestrings, points
from shapely.geometry import LineString, Polygon

from . import roof_line_field as field
from . import vicmap_fold_support as support
from . import vicmap_seam_candidates as seams

KINDS = field.KINDS


def native_maps(photo, roof, g):
    pixels, origin, step = field.chip(photo, roof, g)
    session, _ = field.registered()
    # Typed crease and junction probabilities are scalar. Double-angle orientation
    # rotates by 180 degrees for each quarter turn and must be aligned before averaging.
    values = []
    for turn in range(4):
        raw = np.rot90(field.maps(session, np.rot90(pixels, turn)), -turn, axes=(1, 2))[:6].copy()
        if turn % 2:
            raw[4:6] *= -1
        values.append(raw)
    raw = np.mean(values, axis=0)
    return (
        np.concatenate([1 / (1 + np.exp(-np.clip(raw[:4], -25, 25))), np.tanh(raw[4:])]),
        origin,
        step,
    )


def intersections(corners, g):
    """Pairs of inward-bisecting rays propose a common hip or valley terminus."""
    p, v = corners.points, corners.direction
    if len(p) < 2 or len(p) > 120:
        return np.empty((0, 2, 2)), np.empty((0, 2))
    i, j = np.triu_indices(len(p), 1)
    delta = p[j] - p[i]

    def cross(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    det = cross(v[i], v[j])
    denom = np.where(abs(det) > 0.35, det, 1)
    a, b = cross(delta, v[j]) / denom, cross(delta, v[i]) / denom
    ok = (abs(det) > 0.35) & (np.minimum(a, b) * g >= 0.65) & (np.maximum(a, b) * g < 21)
    i, j, a = i[ok], j[ok], a[ok]
    nodes = p[i] + a[:, None] * v[i]
    arms = np.stack((np.stack((p[i], nodes), 1), np.stack((p[j], nodes), 1)), 1)
    if not len(arms):
        return np.empty((0, 2, 2)), np.empty((0, 2))
    valid = (
        covers(corners.roof.buffer(0.025 / g), linestrings(arms.reshape(-1, 2, 2)))
        .reshape(-1, 2)
        .all(1)
    )
    return arms[valid].reshape(-1, 2, 2), nodes[valid]


def unique_nodes(nodes, g, separation, limit):
    out = []
    for p in nodes:
        if not out or np.linalg.norm(np.asarray(out) - p, axis=1).min() * g >= separation:
            out.append(p)
        if len(out) == limit:
            break
    return np.asarray(out).reshape(-1, 2)


def proposal_paths(roof, g, maps, origin, step, view, corners, prior, attachments):
    old = np.asarray([[q["points"][0], q["points"][-1]] for q in prior], float).reshape(-1, 2, 2)
    parts = [Polygon(a["ring"], a.get("holes", [])) for a in attachments if a.get("ring")]
    shell = roof.buffer(0.035 / g)
    for part in parts:
        if part.is_valid:
            # Ignore eave contact with the attachment, but exclude its interior.
            shell = shell.difference(part.buffer(-0.08 / g))
    learned = field._junctions(maps[3], roof, origin, step, step * g, prior)
    peaks = np.asarray([p * step + origin for p, score in learned if score >= 0.105]).reshape(-1, 2)
    arms, ridgenodes = intersections(corners, g)
    optics = view.segments / view.scale + view.origin
    sizes = np.linalg.norm(optics[:, 0] - optics[:, 1], axis=1) * g
    optics = optics[np.argsort(-sizes)[:75]]
    optics = optics[np.linalg.norm(optics[:, 0] - optics[:, 1], axis=1) * g >= 1.0]
    meets = seams.intersecting_junctions(optics[:32], g)
    inner = support.nodes(old, roof, g)
    available = np.vstack([inner, peaks[:26], ridgenodes, meets])
    if len(available):
        available = available[
            covers(roof, points(available))
            & (distance(roof.boundary, points(available)) * g > 0.32)
        ]
    inside = unique_nodes(available, g, 0.50, 42)
    eaves = corners.points
    # Two-sided eave projections require no unbroken image edge under a tree or shadow.
    possible = [*arms, *optics]
    if len(inside):
        for e, direction in zip(eaves, corners.direction, strict=True):
            delta = inside - e
            length = np.linalg.norm(delta, axis=1)
            align = (delta @ direction) / np.maximum(length, 1e-8)
            indices = np.flatnonzero((align > 0.72) & (length * g < 22))
            for j in indices[np.argsort((1 - align[indices]) * 9 + length[indices] * g * 0.08)[:8]]:
                possible.append([e, inside[j]])
        i, j = np.triu_indices(len(inside), 1)
        possible.extend(np.stack((inside[i], inside[j]), axis=1))
    # Keep single-ended photographic evidence: the nearest credible joint on the
    # continuation can extend a short detected edge; a second visible end is optional.
    anchors = np.vstack([eaves, inside])
    if len(anchors):
        for path in optics:
            d = path[1] - path[0]
            d /= max(np.linalg.norm(d), 1e-8)
            opts = []
            for end in (0, 1):
                off = (anchors - path[end]) * g
                along = off @ (d if end else -d)
                side = abs(off @ (d[::-1] * [-1, 1]))
                ix = np.flatnonzero((along >= -0.8) & (along <= 4.0) & (side < 0.44))
                opts.append(
                    [
                        path[end],
                        *(anchors[k] for k in ix[np.argsort(abs(along[ix]) * 0.25 + side[ix])[:2]]),
                    ]
                )
            possible.extend([a, b] for a in opts[0] for b in opts[1])
    if not possible:
        return np.empty((0, 2, 2))
    paths = np.asarray(possible, dtype=float).reshape(-1, 2, 2)
    lengths = np.linalg.norm(paths[:, 0] - paths[:, 1], axis=1) * g
    paths = paths[(lengths >= 1.1) & (lengths < 55)]
    paths = paths[covers(shell, linestrings(paths))]
    if not len(paths):
        return paths
    start, end = paths[:, 0], paths[:, 1]
    reverse = (start[:, 0] > end[:, 0]) | ((start[:, 0] == end[:, 0]) & (start[:, 1] > end[:, 1]))
    paths[reverse] = paths[reverse, ::-1]
    key = np.rint(paths.reshape(-1, 4) * g / 0.16).astype(int)
    return paths[np.sort(np.unique(key, axis=0, return_index=True)[1])]


def features(paths, view, corners, maps, origin, step, edge):
    if not len(paths):
        return np.empty((0, 0))
    data = support.fold_features(view, corners, paths, edge)
    d = (paths[:, 1] - paths[:, 0]) / step
    axis = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-7)
    normal = axis[:, ::-1] * [-1, 1]
    pix = (paths - origin) / step
    stations = pix[:, :1] + np.linspace(0.07, 0.93, 21)[None, :, None] * d[:, None]
    flanks = normal[:, None] * max(1.1, 0.42 / (step * corners.g))
    extras = []
    for band in maps[:3]:
        v = field._sample(band, stations)
        background = (
            field._sample(band, stations - flanks) + field._sample(band, stations + flanks)
        ) / 2
        extras.extend(
            [
                v.mean(1),
                np.quantile(v, 0.2, axis=1),
                np.quantile(v, 0.8, axis=1),
                (v - background).mean(1),
            ]
        )
    ends = np.sort(field._sample(maps[3], pix), axis=1)
    u, v = axis.T
    orientation = (u * u - v * v)[:, None] * field._sample(maps[4], stations) + (2 * u * v)[
        :, None
    ] * field._sample(maps[5], stations)
    box = np.asarray(corners.roof.minimum_rotated_rectangle.exterior.coords)
    side = box[1] - box[0]
    c = np.clip(abs(axis @ (side / max(1e-8, np.linalg.norm(side)))), 0, 1)
    extras.extend(
        [
            ends[:, 0],
            ends[:, 1],
            orientation.mean(1),
            np.quantile(orientation, 0.2, axis=1),
            np.maximum(c, np.sqrt(1 - c * c)),
        ]
    )
    return np.column_stack((data, *extras)).astype(np.float32)


class Observation:
    def __init__(self, photo, roof, g, prior, attachments, edge):
        self.view = support.reader(photo, roof, g)
        self.corners = support.Corners(roof, g)
        self.maps, self.origin, self.step = native_maps(photo, roof, g)
        self.edge = edge
        self.paths = proposal_paths(
            roof, g, self.maps, self.origin, self.step, self.view, self.corners, prior, attachments
        )

    def describe(self, paths):
        return features(
            paths, self.view, self.corners, self.maps, self.origin, self.step, self.edge
        )


def conflicts(path, other, g):
    if support.overlaps(path, other, 0.48 / g):
        return True
    a, b = LineString(path), LineString(other)
    if not a.crosses(b):
        return False
    joint = np.asarray(a.intersection(b).coords[0])
    # A near-end T-junction can touch a continuous ridge. Two crossing interiors cannot.
    return (
        min(np.linalg.norm(path - joint, axis=1).min(), np.linalg.norm(other - joint, axis=1).min())
        * g
        > 0.4
    )


def draw(prior, paths, scores, g, policy):
    """Keep the inherited graph unless the new selector has strong evidence to change it."""
    levels, drop, limit = policy["add"], policy["retain"], policy["limit"]
    kept, output = [], []
    for i, item in enumerate(prior):
        old = KINDS.index(item["kind"]) + 1
        k = 1 + int(np.argmax(scores[i, 1:]))
        if not policy.get("preserveExisting", False):
            if scores[i, 1:].max() < drop:
                continue
            if scores[i, k] > max(0.65, 3 * scores[i, old]):
                item = {**item, "kind": KINDS[k - 1]}
        output.append(item)
        kept.append(paths[i])
    offset = len(prior)
    if not limit:
        return output
    typed = scores[offset:, 1:]
    kinds = typed.argmax(1) if len(typed) else np.empty(0, int)
    maximum = typed[np.arange(len(typed)), kinds]
    selected = 0
    for j in np.argsort(-maximum, kind="stable"):
        k = int(kinds[j])
        path = paths[offset + j]
        if maximum[j] < levels[k] or any(conflicts(path, p, g) for p in kept):
            continue
        output.append(
            dict(
                kind=KINDS[k],
                points=path.round(5).tolist(),
                probability=round(float(maximum[j]), 5),
                source="vicmap-junction-folds",
            )
        )
        kept.append(path)
        selected += 1
        if selected >= limit:
            break
    return output


def probabilities(weights, x):
    """Apply the exported four-class boosted trees without a training runtime."""
    values = np.broadcast_to(weights["bias"], (len(x), 4)).copy()
    for tree, (feature, threshold, left, right, leaf) in enumerate(
        zip(
            *(weights[name] for name in ("feature", "threshold", "left", "right", "value")),
            strict=True,
        )
    ):
        loc = np.zeros(len(x), dtype=int)
        for _ in range(int(weights["depth"])):
            f = feature[loc]
            advance = f >= 0
            if not advance.any():
                break
            cur = loc[advance]
            loc[advance] = np.where(x[advance, f[advance]] <= threshold[cur], left[cur], right[cur])
        values[:, tree % 4] += leaf[loc]
    values -= values.max(axis=1, keepdims=True)
    prob = np.exp(values)
    return prob / prob.sum(axis=1, keepdims=True)
