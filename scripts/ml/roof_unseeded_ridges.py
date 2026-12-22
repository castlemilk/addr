"""Recover missing gable and hip-ended crests from the earlier survey and the native aerial."""

import hashlib
import json
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations

import numpy as np
from shapely.geometry import LineString, Point

from . import roof_gable_eaves as parent
from . import roof_surface_crests as surface

steps = surface.steps
base = surface.base
VERSION = "surveyed-roof-topologies-v27"
REGISTRATION = parent.REGISTRATION.with_name(VERSION + ".json")
WEIGHTS = parent.REGISTRATION.with_name("surface-crest-weights-v27.json")
unit = surface.unit
normal = surface.normal


@dataclass
class Crest:
    raw: np.ndarray
    points: np.ndarray
    probability: float
    ends: tuple


class Evidence:
    def __init__(self, photo, roof, g, xyz, original, weights):
        self.roof, self.g, self.xyz = roof, g, xyz
        self.image = base.parent.Aerial(photo, roof, g, original)
        self.planes = surface.Planes(xyz)
        self.ring = np.asarray(roof.exterior.coords) * g
        self.weights = weights


def in_roof(f, p):
    return f.roof.buffer(0.025 / f.g).covers(LineString(p / f.g))


def boundary(f, q):
    """Intersect the ridge bearing with a transverse end wall close to the measured crest."""
    u, _ = unit(q)
    p = q[1]
    best = None
    for a, b in zip(f.ring[:-1], f.ring[1:], strict=True):
        side, length = unit(np.array([a, b]))
        if length < 1.2 or abs(side @ u) > 0.50:
            continue
        hit = base.intersection(q, np.array([a, b]))
        if hit is None or LineString([a, b]).distance(Point(hit)) > 0.035:
            continue
        dist = (hit - p) @ u
        if -1.3 < dist < 2.8 and (best is None or abs(dist) < best[0]):
            best = abs(dist), hit
    return None if best is None else best[1]


def edge_contrast(f, tip, u):
    band = tip + np.linspace(-0.85, 0.85, 9)[:, None] * normal(u)
    delta = f.image.sample(band - 0.22 * u) - f.image.sample(band + 0.22 * u)
    return (
        float(np.quantile(np.sign(np.median(delta)) * delta, 0.25))
        if np.isfinite(delta).all()
        else 0.0
    )


def terminal(f, raw, photo, end):
    physical = raw[[1 - end, end]]
    drawing = photo[[1 - end, end]]
    u, _ = unit(physical)
    t = np.arange(-2.4, 3.01, 0.15)
    grid = (
        physical[1] + t[:, None, None] * u + np.array([-0.25, 0, 0.25])[None, :, None] * normal(u)
    )
    _, z, ok = f.planes.sample(grid)
    heights = np.median(z, axis=1)
    good = ok.sum(1) >= 2
    rear = good & (t < -0.6)
    if rear.sum() < 6:
        return drawing[1], "open"
    level = np.median(heights[rear])
    eave = boundary(f, drawing)
    if eave is not None:
        at = (eave - drawing[1]) @ u
        present = good & (abs(heights - level) < 0.22)
        behind = (t > at - 1.7) & (t < at - 0.40)
        beyond = (t > at + 0.40) & (t < at + 1.6)
        clipped = parent.observed_eave(f.image, f.xyz, np.array([drawing[0], eave]))
        if clipped is not None:
            return clipped[0], "eave"
        if (
            behind.sum() >= 4
            and beyond.sum() >= 3
            and present[behind].mean() >= 0.70
            and present[beyond].mean() < 0.34
        ):
            choices = []
            for shift in np.arange(-0.9, 0.46, 0.12):
                pt = eave + shift * u
                if not in_roof(f, np.array([drawing[0], pt])):
                    continue
                optical = edge_contrast(f, pt, u)
                if optical > 15:
                    choices.append((min(optical, 95) - 12 * abs(shift), pt))
            if choices:
                return max(choices, key=lambda v: v[0])[1], "eave"
            if abs(at) < 0.50 and np.count_nonzero(present[behind]) >= 5:
                return eave, "eave"
    # Fit the longitudinal height profile of a level crown meeting a sloping
    # hip end. Both sides of the break must have data and agree at one elevation.
    best = None
    for at in np.arange(-1.15, 1.66, 0.12):
        inside = good & (t >= at - 1.75) & (t <= at - 0.15)
        outside = good & (t >= at + 0.20) & (t <= at + 1.55)
        if min(inside.sum(), outside.sum()) < 5 or np.ptp(t[outside]) < 0.74:
            continue
        crown = np.median(heights[inside])
        falling, intercept = np.polyfit(t[outside] - at, heights[outside], 1)
        if (
            not -0.95 < falling < -0.17
            or abs(crown - intercept) > 0.13
            or abs(crown - level) > 0.14
        ):
            continue
        loss = (
            np.quantile(abs(heights[inside] - crown), 0.82)
            + np.quantile(abs(heights[outside] - (intercept + falling * (t[outside] - at))), 0.82)
            + abs(crown - intercept)
        )
        if loss < 0.18 and (best is None or loss < best[0]):
            best = (loss, drawing[1] + at * u)
    if best is not None:
        return best[1], "hip"
    # A single wing can end at a higher or lower neighbouring roof. Keep its
    # true step separate from a continuous valley or a piece of flashing.
    best = None
    for at in np.arange(-0.9, 1.56, 0.12):
        inside = good & (t >= at - 1.45) & (t <= at - 0.25)
        outside = good & (t >= at + 0.30) & (t <= at + 1.45)
        if min(inside.sum(), outside.sum()) < 5:
            continue
        a, b = heights[inside], heights[outside]
        if (
            abs(np.median(a) - level) > 0.14
            or abs(np.median(a) - np.median(b)) < 0.33
            or max(np.ptp(a), np.ptp(b)) > 0.27
        ):
            continue
        pt = drawing[1] + at * u
        contrast = edge_contrast(f, pt, u)
        if contrast > 14 and (best is None or contrast > best[0]):
            best = contrast, pt
    return (best[1], "height_step") if best else (drawing[1], "open")


def crests(f):
    candidates = []
    for raw in surface.tracks(f.planes, f.roof, f.g):
        p = surface.registered(f.image, f.xyz, raw)
        x = surface.features(f.xyz, f.image, p)
        probability = base.probability(x, f.weights)
        if probability < f.weights["threshold"] or x is None or x[-3] < 5 or not in_roof(f, p):
            continue
        endpoints = [terminal(f, raw, p, i) for i in (0, 1)]
        refined = np.array([item[0] for item in endpoints])
        if unit(refined)[1] < 2.65 or not in_roof(f, refined):
            continue
        candidates.append(Crest(raw, refined, probability, tuple(item[1] for item in endpoints)))
    return candidates


def clip_return(f, edge):
    """A photographed crest may terminate on a re-entrant eave next to a courtyard."""
    if in_roof(f, edge):
        return edge
    clipped = LineString(edge / f.g).intersection(f.roof)
    if clipped.geom_type != "LineString" or clipped.is_empty:
        return None
    points = np.asarray(clipped.coords)[[0, -1]] * f.g
    if unit(points)[0] @ unit(edge)[0] < 0:
        points = points[::-1]
    if max(np.linalg.norm(points - edge, axis=1)) > 0.38 or unit(points)[1] < 0.65:
        return None
    return points


def pair_step(f, a, b):
    i, j = np.unravel_index(np.argmin(np.linalg.norm(a.raw[:, None] - b.raw, axis=2)), (2, 2))
    u, la = unit(a.raw[[1 - i, i]])
    v, lb = unit(b.raw[[j, 1 - j]])
    separation = b.raw[j] - a.raw[i]
    if (
        min(la, lb) < 3
        or u @ v < 0.971
        or not 0.72 < abs(separation @ normal(u)) < 7.2
        or not -1.1 < separation @ u < 3.2
    ):
        return None
    axis = (u + v) / np.linalg.norm(u + v)
    n = normal(axis)
    centre = (a.raw[i] + b.raw[j]) * 0.5
    # Optical positions and laser points can differ by a few native pixels.
    # One cut station must establish a transverse height jump and a visible edge.
    best = None
    for at in np.arange(-1.32, 1.33, 0.12):
        cut = centre + at * axis + np.array([[-1], [1]]) * n
        physical = np.array([base.intersection(p, cut) for p in [a.raw, b.raw]])
        photographed = np.array([base.intersection(p, cut) for p in [a.points, b.points]])
        if max(np.linalg.norm(physical - np.array([a.raw[i], b.raw[j]]), axis=1)) > 2:
            continue
        jumps = steps.step_stations(f, physical, axis)
        if not jumps:
            continue
        for fraction in (1.0, 0.5, 0.0):
            intended = physical + fraction * (photographed - physical)
            edge = clip_return(f, intended)
            if edge is None or not all(
                in_roof(f, np.array([p.points[1 - k], tip]))
                for p, k, tip in zip((a, b), (i, j), edge, strict=True)
            ):
                continue
            x = edge[0] + np.linspace(0.06, 0.94, 17)[:, None] * (edge[1] - edge[0])
            light = np.median(
                abs(f.image.sample(x + 0.25 * axis) - f.image.sample(x - 0.25 * axis))
            )
            if not np.isfinite(light) or light < 9:
                continue
            quality = (
                min(light, 65) / 25
                + 0.24 * len(jumps)
                - 0.18 * abs(at)
                + 0.14 * fraction
                - 0.62 * np.max(np.linalg.norm(edge - intended, axis=1))
            )
            if best is None or quality > best[0]:
                best = quality, i, j, edge, jumps
    return best


def connect_hip(f, candidate, lines):
    p = candidate.points.copy()
    for i, kind in enumerate(candidate.ends):
        if kind != "hip":
            continue
        ends = [
            np.asarray(pt) * f.g
            for row in lines
            if row["kind"] in ("hip", "valley")
            for pt in row["points"]
        ]
        nearby = [pt for pt in ends if np.linalg.norm(pt - p[i]) <= 0.58]
        if nearby:
            pt = min(nearby, key=lambda v: np.linalg.norm(v - p[i]))
            q = p.copy()
            q[i] = pt
            if abs(unit(q)[0] @ unit(p)[0]) > 0.995 and in_roof(f, q):
                p = q
    return replace(candidate, points=p)


def conflict(p, existing, g):
    u, length = unit(p)
    line = LineString(p)
    for row in existing:
        q = np.asarray(row["points"]) * g
        v, other = unit(q)
        geom = LineString(q)
        if abs(u @ v) > 0.956:
            overlap = line.intersection(geom.buffer(0.86, cap_style="flat")).length
            if overlap > max(0.68, 0.18 * min(length, other)):
                return True
        crossing = line.intersection(geom)
        if not crossing.is_empty and all(crossing.distance(Point(tip)) > 0.12 for tip in p):
            return True
    return False


def crossing_false_valley(f, r, proposed, protected):
    # Only a machine valley intersecting the proposed pair can be withdrawn.
    if (
        r["kind"] != "valley"
        or r["id"] in protected
        or r.get("checked")
        or r.get("humanEdited")
        or r.get("source") not in base.MACHINE
    ):
        return None
    q = np.asarray(r["points"]) * f.g
    v, length = unit(q)
    if not any(
        0.76 < abs(unit(p)[0] @ v) and LineString(p).crosses(LineString(q)) for p in proposed
    ):
        return None
    n = normal(v)
    centres = q[0] + np.linspace(0.12, 0.88, 7)[:, None] * length * v
    observed = []
    for shift in (-0.38, 0, 0.38):
        xy = centres + shift * n
        a, za, oa = f.planes.sample(xy - 0.74 * n)
        b, zb, ob = f.planes.sample(xy + 0.74 * n)
        left, right = a @ n, b @ n
        ok = oa & ob
        if ok.sum() < 6 or np.any(ok & (left < -0.07) & (right > 0.07)):
            return None
        continuous = abs(za + 0.74 * left - zb + 0.74 * right) < 0.24
        contrary = (left > 0.12) | (right < -0.12)
        if np.count_nonzero(ok & continuous & contrary) < 5:
            return None
        observed.append(int(np.count_nonzero(ok & (left > 0.09) & (right < -0.09))))
    return dict(convexStations=observed, surveyedStations=7) if max(observed) >= 4 else None


def line_record(c, g):
    points = (c.points / g).round(4).tolist()
    key = hashlib.sha256(np.asarray(sorted(points), dtype="<f8").tobytes()).hexdigest()[:12]
    return dict(
        id="surface-ridge-" + key,
        kind="ridge",
        points=points,
        score=round(c.probability, 6),
        source="measuredSurfaceCrest",
        endTypes=list(c.ends),
    )


def layer(f, src, candidates, pairs):
    lines = list(src["lines"])
    joins = list(src.get("gableAbutments", []))
    edits = []
    used = set()
    protected = base.parent.weighted.pending(src)
    protected.update(k for entry in joins for k in entry["ridges"])
    protected.update(
        item["after"]["id"]
        for edit in src.get("endpointCompletionEdits", [])
        for item in edit["lines"]
    )
    marked_tips = [
        np.asarray(a["point"]) * f.g
        for a in src.get("apexes", [])
        if a.get("checked") or a.get("humanEdited")
    ]
    protected.update(
        row["id"]
        for row in lines
        if any(
            np.min(np.linalg.norm(np.asarray(row["points"]) * f.g - tip, axis=1)) < 0.25
            for tip in marked_tips
        )
    )
    for _, ia, ib, i, j, edge, jumps in pairs:
        if ia in used or ib in used:
            continue
        additions = []
        for index, k, tip in [(ia, i, edge[0]), (ib, j, edge[1])]:
            c = connect_hip(f, candidates[index], lines)
            p = c.points.copy()
            p[k] = tip
            ends = list(c.ends)
            ends[k] = "gable_step"
            if not in_roof(f, p):
                break
            additions.append(replace(c, points=p, ends=tuple(ends)))
        if len(additions) != 2 or all("open" in v.ends for v in additions):
            continue
        removed = []
        retained = []
        for row in lines:
            proof = crossing_false_valley(f, row, [v.points for v in additions], protected)
            if proof is not None:
                removed.append(dict(line=row, evidence=proof))
            else:
                retained.append(row)
        first, second = additions
        added = [line_record(v, f.g) for v in additions]
        if conflict(first.points, retained, f.g) or conflict(
            second.points, [*retained, added[0]], f.g
        ):
            continue
        lines = retained + added
        ids = [r["id"] for r in added]
        visible = [r["points"][k] for r, k in zip(added, (i, j), strict=True)]
        joins.append(
            dict(
                kind="gable_abutment",
                ridges=ids,
                visibleJoinPoints=visible,
                removedValleys=removed,
                evidence="two_measured_crests",
            )
        )
        edits.append(
            dict(kind="paired_gables", lines=ids, step=visible, heightJumpsM=jumps, removed=removed)
        )
        used.update((ia, ib))
    for i in sorted(range(len(candidates)), key=lambda k: -candidates[k].probability):
        if i in used or "open" in candidates[i].ends:
            continue
        c = connect_hip(f, candidates[i], lines)
        if conflict(c.points, lines, f.g):
            continue
        r = line_record(c, f.g)
        lines.append(r)
        edits.append(dict(kind="single_crest", lines=[r["id"]], ends=list(c.ends)))
    return {**src, "lines": lines, "gableAbutments": joins, "surfaceCrestEdits": edits}


@lru_cache(maxsize=2)
def checkpoint(card, weights, code, surface_code, parent_hash):
    reg = json.loads(card)
    learned = json.loads(weights)
    if (
        reg["code"] != code
        or reg["parent"] != parent_hash
        or reg["weights"] != hashlib.sha256(weights).hexdigest()
        or learned["surfaces"] != surface_code
        or learned["features"] != list(surface.FEATURES)
    ):
        raise ValueError(
            "The surface crest detector and weights do not match the registered checkpoint"
        )
    return learned["ridge"]


def apply(photo, roof, g, graph, xyz=None, original=None):
    digest = base.parent.weighted.file_hash
    if graph.get("version") != parent.VERSION or graph.get("checkpointSha256") != digest(
        parent.REGISTRATION
    ):
        raise ValueError("Unseeded ridge recovery needs the v26.2 graph")
    weights = checkpoint(
        REGISTRATION.read_bytes(),
        WEIGHTS.read_bytes(),
        digest(__file__),
        digest(surface.__file__),
        graph["checkpointSha256"],
    )
    if original is not None and xyz is not None and len(xyz) >= 50:
        f = Evidence(photo, roof, g, xyz, original, weights)
        candidates = crests(f)
        pairs = []
        for a, b in combinations(range(len(candidates)), 2):
            p = pair_step(f, candidates[a], candidates[b])
            if p:
                score, i, j, edge, jumps = p
                pairs.append((score, a, b, i, j, edge, jumps))
        pairs.sort(key=lambda v: -v[0])
        out = {
            **layer(f, graph, candidates, pairs),
            "reviewCrests": layer(f, graph["reviewCrests"], candidates, pairs),
        }
    else:
        out = {
            **graph,
            "surfaceCrestEdits": [],
            "reviewCrests": {**graph["reviewCrests"], "surfaceCrestEdits": []},
        }
    return {**out, "version": VERSION, "checkpointSha256": digest(REGISTRATION)}
