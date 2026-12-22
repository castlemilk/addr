"""Turn observed changes of roof slope into a common graph of straight edges."""

from collections import defaultdict

import cv2
import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def paths(labels, mask):
    """Trace each contact once. Half-cell corner coordinates are shared by all incident paths."""
    adj = defaultdict(set)
    for y, x in np.argwhere((labels[:, 1:] != labels[:, :-1]) & mask[:, 1:] & mask[:, :-1]):
        a, b = (x + 0.5, y - 0.5), (x + 0.5, y + 0.5)
        adj[a].add(b)
        adj[b].add(a)
    for y, x in np.argwhere((labels[1:] != labels[:-1]) & mask[1:] & mask[:-1]):
        a, b = (x - 0.5, y + 0.5), (x + 0.5, y + 0.5)
        adj[a].add(b)
        adj[b].add(a)
    ends = {p for p in adj if len(adj[p]) != 2}
    traced = set()
    result = []
    for a in [*sorted(ends), *sorted(set(adj) - ends)]:
        for p in sorted(adj[a]):
            if (a, p) in traced:
                continue
            chain = [a]
            previous, current = a, p
            while True:
                chain.append(current)
                traced.update(((current, previous), (previous, current)))
                if current in ends or current == a:
                    break
                following = next(q for q in adj[current] if q != previous)
                previous, current = current, following
            result.append(np.asarray(chain))
    return result


def segments(chains, field, tolerance):
    spans = []
    for p in chains:
        if len(p) < 2:
            continue
        simple = cv2.approxPolyDP(
            p.astype(np.float32), tolerance, bool(np.array_equal(p[0], p[-1]))
        ).reshape(-1, 2)
        if np.array_equal(p[0], p[-1]):
            if len(simple) < 3:
                continue
            start = np.where((p == simple[0]).all(1))[0][0]
            p = np.concatenate([p[start:-1], p[: start + 1]])
            simple = np.vstack([simple, simple[0]])
        idx = 0
        for pt in simple[1:]:
            ix = np.where((p[idx + 1 :] == pt).all(axis=1))[0]
            if not len(ix):
                continue
            end = idx + 1 + ix[0]
            spans.append(field.source(p[idx : end + 1]))
            idx = end
    return spans


def corner_landing(p, q, roof, g, field):
    """Continue the observed line to its first eave. Nearby measured corners can anchor a hip."""
    ray = LineString([q, p + unit(p - q) * (2.5 + 2 * field.metres) / g])
    cross = ray.intersection(roof.boundary)
    candidates = [
        s for s in getattr(cross, "geoms", (cross,)) if s.geom_type == "Point" and not s.is_empty
    ]
    point = Point(p)
    landing = (
        min(candidates, key=point.distance)
        if candidates
        else nearest_points(point, roof.boundary)[1]
    )
    loc = np.asarray(landing.coords[0])
    max_gap = max(1.25, field.metres * 3)
    if np.linalg.norm(loc - p) * g > max_gap:
        return p
    rings = [
        ring
        for part in getattr(roof, "geoms", (roof,))
        for ring in (part.exterior, *part.interiors)
    ]
    choices = []
    for ring in rings:
        coords = np.asarray(ring.coords[:-1])
        dist = np.linalg.norm(coords - loc, axis=1) * g
        for i in np.flatnonzero(dist <= min(1.15, max(0.55, field.metres * 2))):
            if (
                abs(
                    unit(coords[i - 1] - coords[i])
                    @ unit(coords[(i + 1) % len(coords)] - coords[i])
                )
                > 0.90
            ):
                continue
            if unit(coords[i] - q) @ unit(p - q) >= 0.94:
                choices.append((dist[i], i, coords[i]))
    if choices:
        loc = min(choices, key=lambda a: a[:2])[2]
    # Tiny overshoot lets GEOS node the eave even when an intersection rounded
    # inside. Only the final clipped polygons are returned.
    return loc + unit(loc - q) * 0.025 / g


def align(spans, field, roof, g, baseline, policy):
    lines = [np.asarray(r["points"]) for r in baseline if r["kind"] in ("ridge", "hip", "valley")]
    lines = np.asarray(lines, float).reshape(-1, 2, 2)
    if len(lines):
        vec = lines[:, 1] - lines[:, 0]
        norms = np.maximum(1e-7, np.linalg.norm(vec, axis=1))
        vec = vec / norms[:, None]
    nodes = defaultdict(list)
    joints = {}
    for idx, p in enumerate(spans):
        a, b = p[[0, -1]]
        if np.linalg.norm(b - a) < 1e-7:
            continue
        center = p.mean(0)
        _, _, vt = np.linalg.svd(p - center, full_matrices=False)
        u = vt[0] * (1 if vt[0] @ (b - a) >= 0 else -1)
        n = np.array([-u[1], u[0]])
        if len(lines):
            length = np.linalg.norm(b - a)
            proj = (lines - center) @ u
            overlap = np.maximum(
                0, np.minimum(proj.max(1), length / 2) - np.maximum(proj.min(1), -length / 2)
            )
            sep = abs((lines.mean(axis=1) - center) @ n) * g
            angle = abs(vec @ u)
            valid = (
                (overlap > 0.42 * np.minimum(length, norms))
                & (sep < policy["photoSnapM"])
                & (angle > 0.955)
            )
            if valid.any():
                ix = int(np.argmax(np.where(valid, overlap * angle**8 / (1 + (3 * sep) ** 2), -1)))
                u = vec[ix] * (1 if vec[ix] @ u >= 0 else -1)
                n = np.array([-u[1], u[0]])
                center = lines[ix].mean(0)
        for j, v in enumerate((a, b)):
            key = tuple(v)
            nodes[key].append((idx, j, n, n @ center))
    for key, incident in nodes.items():
        p = np.asarray(key)
        mat = np.stack([v[2] for v in incident])
        obs = np.array([v[3] for v in incident])
        shift = np.linalg.solve(mat.T @ mat + 0.15 * np.eye(2), mat.T @ (obs - mat @ p))
        joints[key] = p + shift * min(1, (1.05 / g) / max(np.linalg.norm(shift), 1e-7))
    edges = []
    for p in spans:
        ends = [tuple(p[0]), tuple(p[-1])]
        if any(k not in joints for k in ends):
            continue
        a, b = (joints[k] for k in ends)
        # Terminations at a masked boundary are projected to the actual eave
        # (including courtyards); interior junctions share one solved position.
        qa = corner_landing(a, b, roof, g, field) if len(nodes[ends[0]]) == 1 else a
        qb = corner_landing(b, a, roof, g, field) if len(nodes[ends[1]]) == 1 else b
        if np.linalg.norm(qb - qa) * g > 0.03:
            edges.append(LineString([qa, qb]))
    return edges
