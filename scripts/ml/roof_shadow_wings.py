"""Companion plane fitted across a wing, including a flush outlet."""

import numpy as np
from shapely import covers, linestrings
from shapely.affinity import scale
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from . import roof_shadow_evidence as core
from .intersecting_pitch_evidence import corners, cross, units

norm = np.linalg.norm


def sections(poly):
    ring = np.asarray(poly.exterior.coords)[:-1]
    if len(ring) > 36 or len(ring) < 5 or poly.interiors:
        return
    edge = np.roll(ring, -1, axis=0) - ring
    rays = units(edge)
    bend = cross(np.roll(rays, 1, axis=0), rays)
    bases = []
    for k in np.where(bend < -0.38)[0]:
        a = ring[k]
        # The eave can either meet a second step or run flush with a wall.
        for u in [rays[k - 1], -rays[k]]:
            det = cross(u, edge)
            valid = abs(det) > 0.06
            along = cross(ring - a, edge) / np.where(valid, det, 1)
            part = cross(ring - a, u) / np.where(valid, det, 1)
            distances = along[valid & (along > 0.25) & (part >= -0.001) & (part <= 1.001)]
            if not len(distances):
                continue
            d = distances.min()
            if 2.6 < d < 15.4:
                bases.append([a, a + d * u])
        # Splayed ends on an attached bay need not be right angles.
        for j in np.where(bend < -0.38)[0]:
            if j > k and 2.6 < norm(ring[j] - a) < 15.4:
                bases.append([a, ring[j]])
    if not bases:
        return
    base = np.asarray(bases)
    base = base[
        np.arange(len(base))[:, None], np.argsort(base[:, :, 0] + base[:, :, 1] * 0.31, axis=1)
    ]
    idx = np.unique(base.reshape(-1, 4).round(2), axis=0, return_index=True)[1]
    a, b = base[idx].transpose(1, 0, 2)
    mid = (a + b) * 0.5
    normal = (b - a)[:, ::-1] * [-1, 1]
    # A finite set of relative plane pitches. One common point fixes both arms.
    pairs = np.concatenate(
        [
            np.stack([mid + f * normal, a, b], axis=1)
            for f in (0.5, -0.5, 0.65, -0.65, 0.85, -0.85, 1.0, -1.0)
        ]
    )
    grown = poly.buffer(0.012)
    covered = covers(grown, linestrings(pairs[:, [1, 0, 2, 1]]))
    pairs = pairs[covered]
    if not len(pairs):
        return
    a, b, c = pairs.transpose(1, 0, 2)
    # Both arms must have room on each side. Reject grazing the roof border.
    deep = poly.buffer(-0.21)
    valid = covers(
        deep, linestrings(np.stack([0.75 * b + 0.25 * a, a, 0.75 * c + 0.25 * a], axis=1))
    )
    if valid.any():
        return pairs[valid]


def bank(photo, shape, g, offset):
    if not shape.is_valid or any(Polygon(h).area * g * g > 0.025 for h in shape.interiors):
        return
    poly = orient(scale(Polygon(shape.exterior), xfact=g, yfact=g, origin=(0, 0)), sign=1.0)
    p = sections(poly)
    if p is None:
        return
    rgb = np.array(photo.convert("RGB"))
    x = core.planes.features(
        rgb, p, poly, corners(poly), core.planes.image_segments(rgb, offset, g), g, offset
    )
    # Sharpened strips measure the two sides and the shared axis consistently.
    tip, left, right = p.transpose(1, 0, 2)
    mid = (left + right) * 0.5
    crest = mid + (mid - tip) * 0.65
    z = np.stack([np.stack([tip, v], axis=1) for v in (left, right, crest)], axis=0)
    a, b, c = np.split(
        core.strips(rgb, core.enhanced(rgb), z.reshape(-1, 2, 2), g, offset)[:, 33::3], 3
    )
    return p, np.column_stack([x, np.minimum(a, b), np.maximum(a, b), c])


def attached(graph, photo, shape, g, trees):
    """An opposing bay needs two step corners or an observed crest with
    an existing arm. Do not force a complete hip roof onto mixed decks.
    """
    e = core.planes
    if graph["roofForm"]["family"] != "mixed" or graph.get("roofFaces"):
        return
    fit = graph.get("planeIntersections", {}).get("alignment")
    offset = np.array(fit["offset"] if fit else [0.0, 0.0])
    batch = bank(photo, shape, g, offset)
    if not batch:
        return
    p, x = batch
    scores = e.parent.parent.parent.probability(x, trees)
    idx = int(np.argmax(scores))
    value = float(scores[idx])
    if value < 0.02:
        return
    tip, a, b = p[idx]
    mid = (a + b) / 2
    if abs(norm(mid - tip) * 2 / norm(b - a) - 1) > 0.04:
        return
    rgb = np.asarray(photo.convert("RGB"))
    traces = [
        e.parent.parent.scan(rgb, g, np.array([tip, t]) / g + offset, limit=0.32)
        for t in (a, b, mid)
    ]
    if min(t["after"] for t in traces) < 5.5:
        return
    old = e.base.previous(graph)
    if len(old) == 1:
        # If an outlet sits flush on a long eave, require the previously
        # observed arm and the crest of the wing to agree on a single point.
        if traces[2]["before"] < 12 or min(t["after"] for t in traces[:2]) < 9 or value < 0.07:
            return
        found = [e.find_arm(graph, g, tip, t) for t in (a, b)]
        same = [(i, n) for i, (q, n) in enumerate(found) if q is not None]
        if len(same) != 1:
            return
        k, node = same[0]
        ridge = units(mid - tip)
        matches = []
        for line in graph["lines"]:
            if line["kind"] != "ridge" or len(line["points"]) != 2:
                continue
            start, end = e.parent.tip_line(line, tip, g)
            if (end - start) @ ridge < 1.1 or units(end - start) @ ridge < 0.98:
                continue
            if norm(start - tip) > norm(mid - tip) or abs(cross(ridge, start - tip)) > 0.35:
                continue
            matches.append((norm(start - tip), line, start))
        if not matches:
            return
        _, crest, start = min(matches, key=lambda z: z[0])
        h = graph
        if norm(node - tip) > 0.15:
            # A lone valley can be anchored directly on the observed ridge.
            if (
                len(
                    [
                        q
                        for q in e.hard_edges(h)
                        if norm(np.asarray(q["points"]) * g - node, axis=1).min() < 0.02
                    ]
                )
                != 1
            ):
                return
            foot = e.parent.tip_line(old[0], node, g)[1]
            changed = {**old[0], "points": (np.array([foot, tip]) / g).tolist()}
            h = {**h, "lines": [changed if v is old[0] else v for v in h["lines"]]}
        else:
            tip = node
        if norm(start - tip) > 0.04:
            if any(
                v is not crest and norm(np.asarray(v["points"]) * g - start, axis=1).min() < 0.02
                for v in e.hard_edges(h)
            ):
                return
            replacement = {
                **crest,
                "points": [
                    (tip / g).tolist() if norm(np.array(w) * g - start) < 0.02 else w
                    for w in crest["points"]
                ],
            }
            h = {
                **h,
                "lines": [replacement if v is crest else v for v in h["lines"]],
                "apexes": [
                    {**q, "point": (tip / g).tolist()}
                    if norm(np.array(q["point"]) * g - start) < 0.02
                    else q
                    for q in h.get("apexes", [])
                ],
            }
        if not e.parent.parent.legal(e.hard_edges(h), {old[0]["id"], crest["id"]}, shape, g):
            return
        trial = e.add_arm(h, shape, g, np.array([tip, [b, a][k]]), value)
    elif not old:
        # A projecting bay flares out at both ends, then returns to a
        # shorter, parallel front. Check the aerial on all three axes.
        ring = np.asarray(orient(shape, sign=1.0).exterior.coords[:-1]) * g
        u = units(np.roll(ring, -1, axis=0) - ring)
        turn = cross(np.roll(u, 1, axis=0), u)
        corners = ring[(turn < -0.46) & (turn > -0.92)]
        if len(corners) < 2 or any(norm(corners - t, axis=1).min() > 0.15 for t in [a, b]):
            return
        if min(t["before"] for t in traces) < 2.7 or traces[2]["before"] < 6:
            return
        width = norm(b - a)
        v = units(mid - tip)
        side = ((ring - a) @ units(b - a)) / width
        depth = ((ring - a) @ v) / width
        projecting = (side > 0.03) & (side < 0.97) & (depth > 0.14) & (depth < 0.55)
        front = side[projecting]
        if len(front) != 2 or np.ptp(front) < 0.24 or np.ptp(depth[projecting]) > 0.1:
            return
        trial = e.paired(graph, shape, g, p[idx], value, dict(move=1.1, one=1.1, both=0.02))
    else:
        return
    if trial:
        return trial, value
