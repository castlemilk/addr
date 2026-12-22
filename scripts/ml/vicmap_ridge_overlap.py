"""Estimate a stop where two staggered traces follow adjacent parts of one roof crest."""

import numpy as np
from shapely.geometry import LineString, Point

from . import vicmap_ridge_stops as station


def layout(primary, neighbor, g):
    """Orient the neighbor outward. Distinguish partial staggered overlap from a full parallel pair."""
    a, b = np.asarray(primary), np.asarray(neighbor)
    u = station.units(a[None])[0]
    along = (b - a[1]) @ u * g
    b = b[np.argsort(along)]
    left, right = np.sort(along)
    length = np.linalg.norm(a[1] - a[0]) * g
    secondary = np.linalg.norm(b[1] - b[0]) * g
    angle = station.units(b[None])[0] @ u
    across = (b - a[1]) @ (u[::-1] * [-1, 1]) * g
    if (
        angle < 0.83
        or length < 2.0
        or secondary < 1.45
        or not 0.48 < -left < min(3.7, length * 0.72)
        or right < -0.72
        or right > 10
        or np.min(np.abs(across)) > 1.25
        or np.max(np.abs(across)) > 2.0
    ):
        return None
    return b, np.array(
        [
            length,
            secondary,
            -left,
            right,
            angle,
            abs(across[0]),
            abs(across[1]),
            abs(across[1] - across[0]),
            int(across[0] * across[1] < 0),
        ]
    )


def features(f, pairs, first):
    if len(pairs) > 32:
        return np.vstack([features(f, pairs[i : i + 32], first) for i in range(0, len(pairs), 32)])
    own = np.array([a for a, _, _ in pairs])
    peer = np.array([b for _, b, _ in pairs])
    base = np.array([v for _, _, v in pairs])
    u = station.units(own)
    v = station.units(peer)
    mid = own[:, 1] - 0.5 * base[:, 2, None] * u / f.g
    low = own[:, 1] - base[:, 2, None] * u / f.g
    out = [base, station.sample(f.eave, own), station.sample(f.eave, peer)]
    for points, axis in [(own[:, 1], u), (mid, u), (low, u), (peer[:, 0], -v), (mid, -v)]:
        z = f.features(points, axis, np.zeros(len(u)))
        score = station.endpoint_score(first, z)
        out.extend(
            [score[:, None], z[:, [1, 2, 3, 4, 5, 10, 11, 15, 16, 17, 18, -6, -5, -4, -3, -2, -1]]]
        )
    return np.column_stack(out)


def candidates(f, lines, scope):
    out = []
    edges = np.array([[q["points"][0], q["points"][-1]] for q in lines], float)
    for i, q in enumerate(lines):
        if (
            q["kind"] != "ridge"
            or len(q["points"]) != 2
            or q.get("source") not in ("native junction termination", "native crease")
        ):
            continue
        if scope == "replacement" and q.get("source") != "native junction termination":
            continue
        for end in (0, 1):
            a = edges[i, [1 - end, end]]
            pos = Point(a[1])
            if station.sample(f.eave, a[1].reshape(1, 1, 2)).item() < 0.46:
                continue
            if any(
                pos.distance(LineString(edge)) * f.g <= 0.15
                or pos.distance(LineString(edge).boundary) * f.g <= 0.25
                for j, edge in enumerate(edges)
                if j != i
            ):
                continue
            for j, r in enumerate(lines):
                if j == i or r["kind"] != "ridge" or len(r["points"]) != 2:
                    continue
                plan = layout(a, edges[j], f.g)
                if plan is not None:
                    out.append((i, end, j, (a, *plan)))
    return out


def proposals(f, lines, first, weights):
    rows = candidates(f, lines, "native")
    if not rows:
        return []
    x = features(f, [e[3] for e in rows], first)
    ratios = np.clip(station.endpoint_score(weights, x), 0, 1.0)
    return [
        (i, end, j, float(ratio), float(data[2][2]))
        for (i, end, j, data), ratio in zip(rows, ratios, strict=True)
    ]


def draw(f, base, hypotheses, scope, minimum):
    ls = list(base)
    used = set()
    edits = []
    for i, j, n, ratio, common in sorted(hypotheses, key=lambda h: h[3], reverse=True):
        if (
            i in used
            or n in used
            or (scope == "replacement" and base[i].get("source") != "native junction termination")
        ):
            continue
        shift = ratio * common
        if ratio < minimum or shift < 0.30:
            continue
        p = np.array(ls[i]["points"], float)
        u = p[j] - p[1 - j]
        new = p[j] - shift * u / (np.linalg.norm(u) * f.g)
        others = np.array([[q["points"][0], q["points"][-1]] for m, q in enumerate(ls) if i != m])
        if np.linalg.norm(new - p[1 - j]) * f.g < 1.2 or not station.safe_move(
            f, p[[1 - j, j]], new, others
        ):
            continue
        p[j] = new
        ls[i] = dict(ls[i], points=p.round(5).tolist())
        used.update([i, n])
        edits.append(
            dict(
                line=i,
                end=j,
                neighbor=n,
                overlapM=round(common, 5),
                learnedFraction=round(ratio, 5),
                shiftM=round(-shift, 5),
            )
        )
    return ls, edits
