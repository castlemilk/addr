"""Resolve equal-pitch returns using the eaves, both valley ends and the connected roof graph."""

import json
from functools import cache
from hashlib import sha256

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from . import roof_pitch_meetings as parent
from .intersecting_pitch_evidence import units

VERSION = "valley-stops-v1"
MODEL = parent.MODEL.with_name(VERSION)
base = parent.base
norm = np.linalg.norm


@cache
def weights():
    path = MODEL.with_suffix(".npz")
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    if (
        card["version"] != VERSION
        or sha256(path.read_bytes()).hexdigest() != card["sha256"]
        or card["parent"] != parent.weights()[0]["sha256"]
    ):
        raise ValueError("Unregistered valley stops model")
    with np.load(path, allow_pickle=False) as data:
        return card, dict(data)


def crossed(graph, photo, shape, g):
    """A four-way gable has four valley-to-step transitions. Shadows on
    the high side of the step are poor indicators of its actual length."""
    lines = graph["lines"]
    valleys = base.previous(graph)
    ridges = [v for v in lines if v["kind"] == "ridge" and len(v["points"]) == 2]
    if (
        len(valleys) != 4
        or len(ridges) != 4
        or len(lines) != 8
        or len(shape.exterior.coords) != 5
        or graph.get("visibleSeams")
        or len(graph.get("roofFaces", [])) != 4
        or any(Polygon(h).area * g * g > 0.025 for h in shape.interiors)
        or len({v.get("openInFace") for v in valleys}) != 4
    ):
        return
    # No interior rings or survey heights contribute to the fit.
    corners = np.asarray(shape.exterior.coords[:-1]) * g
    mid = (corners + np.roll(corners, -1, axis=0)) / 2
    centre = corners.mean(0)
    axes = mid - centre
    radius = norm(axes, axis=1)
    dirs = units(axes)
    if (
        radius.min() < 2.4
        or radius.max() > 1.42 * radius.min()
        or np.max(
            abs(
                dirs @ dirs.T
                - np.array([[1, 0, -1, 0], [0, 1, 0, -1], [-1, 0, 1, 0], [0, -1, 0, 1]])
            )
        )
        > 0.05
        or norm(axes - np.roll(axes, 2, axis=0), axis=1).max() > 2.9 * radius.min()
    ):
        return
    crest = np.asarray([v["points"] for v in ridges]) * g
    rays = np.asarray([v["points"] for v in valleys]) * g
    dist = norm(crest - centre, axis=2)
    ends = crest[np.arange(4), dist.argmax(1)]
    if dist.min(1).max() > 0.55 or norm(ends[:, None] - mid, axis=2).min(0).max() > 0.68:
        return
    d = norm(rays - centre, axis=2)
    tips = rays[np.arange(4), d.argmax(1)]
    unit = units(dirs + np.roll(dirs, 1, axis=0))
    match = unit @ units(tips - centre).T
    if d.min(1).max() > 0.55 or match.max(1).min() < 0.965:
        return
    order = match.argmax(1)
    spans = norm(tips[order] - centre, axis=1)
    if spans.min() < 1.8 or spans.max() > 1.55 * spans.min():
        return
    rgb = np.asarray(photo.convert("RGB"))
    # Both sides of a raised strip run along the same axis. Score the
    # two coherent layouts rather than picking four independent shadows.
    run = np.median(spans)
    fits = []
    for parity in [0, 1]:
        arms = []
        for j, axis in enumerate(unit):
            side = j if j % 2 == parity else (j - 1) % 4
            edge = corners[[side, (side + 1) % 4]]
            trials = []
            reference = 0.4 * spans[j] + 0.6 * run
            for shift in np.arange(-0.16, 0.161, 0.04):
                stop = centre + axis * (reference + shift)
                foot = edge[0] + units(edge[1] - edge[0]) * np.dot(
                    stop - edge[0], units(edge[1] - edge[0])
                )
                if norm(stop - foot) < 0.8:
                    continue
                signal = parent.scan(rgb, g, [stop / g, foot / g], limit=0)["before"]
                trials.append(
                    (
                        min(signal, 35) - 33 * abs(shift) - 6 * abs(reference + shift - run),
                        stop,
                        foot,
                    )
                )
            if not trials:
                return
            arms.append(max(trials, key=lambda a: a[0]))
        fits.append((sum(a[0] for a in arms), arms))
    fits.sort(key=lambda a: -a[0])
    score, arms = fits[0]
    if score < 22 or score - fits[1][0] < 4:
        return
    cells = [[centre, mid[j - 1], corners[j], mid[j]] for j in range(4)]
    folds = [
        ("ridge", [centre, v], ridges[np.argmin(norm(ends - v, axis=1))].get("score", 0.5))
        for v in mid
    ]
    folds.extend(
        ("valley", [centre, stop], valleys[order[j]].get("score", 0.5))
        for j, (_, stop, _) in enumerate(arms)
    )
    result = parent.parent.parent.rebuild(
        graph, shape, g, cells, folds, [(centre, 0.8)], "centred crossing gables"
    )
    if result is None:
        return
    returns = []
    for j, (_, stop, foot) in enumerate(arms):
        v = result["lines"][4 + j]
        a = np.array(v["points"][-1])
        if norm(a * g - stop) > 0.12:
            return
        pts = [a.tolist(), (foot / g).tolist()]
        if not shape.buffer(0.002 / g).covers(LineString(pts)):
            return
        returns.append(dict(points=pts, fromValley=v["id"], kind="possible step", reviewOnly=True))
    # The four continuations are geometric hypotheses, not scored folds.
    result["pitchReturns"] = returns
    result["valleyStops"] = dict(
        version=VERSION,
        method="crossed gables",
        returns=returns,
        fitted=[q["id"] for q in result["lines"]],
    )
    return result


def eligible(graph, shape, g):
    return (
        not graph.get("valleyStops")
        and not graph.get("canopyEave")
        and base.active({**graph, "interiorValleys": None}, shape, g)
        and graph.get("roofForm", {}).get("family") in ("pitched", "mixed")
        and not any(
            base.wings.protected(q) for q in (*graph["lines"], *graph.get("visibleSeams", []))
        )
    )


def evidence(graph, photo, shape, g, w):
    data = parent.geometry(photo, shape, g)
    p = parent.generate(data)
    lines = [q for q in graph["lines"] + graph.get("visibleSeams", []) if len(q["points"]) == 2]
    paths = np.vstack([p, np.asarray([q["points"] for q in lines]).reshape(-1, 2, 2) * g])
    if not len(paths):
        return None
    x = parent.features(photo, g, paths, data)
    role = parent.parent.probability(x, parent.weights()[1])
    ends = parent.parent.probability(x, w)
    return proposals(paths, len(p), x, role, ends, data[3], lines)


def proposals(paths, n, x, role, ends, corners, lines):
    pts, axes, reflex, width = corners
    p = paths[:n]
    normed = (role * ends) ** 0.5
    choices = []
    # At a re-entrant corner propose a full eave-to-crease segment.
    # Several votes at distinct lengths must support the same direction.
    for pt, axis in zip(pts[reflex], axes[reflex], strict=True):
        d = norm(p - pt, axis=2)
        end = p[np.arange(n), d.argmax(1)]
        v = end - pt
        ray = units(v)
        good = (d.min(1) < 0.46) & (ray @ axis > 0.92) & (norm(v, axis=1) > 1.45)
        if not good.any():
            continue
        votes = normed[:n] * good
        k = int(votes.argmax())
        near = good & (norm(end - end[k], axis=1) < 0.68)
        support = float(np.partition(votes[near], -2)[-2]) if near.sum() >= 2 else 0.0
        terminal = np.average(end[near], axis=0, weights=np.maximum(votes[near], 1e-8) ** 3)
        choices.append(
            dict(
                start=pt,
                tip=terminal,
                axis=axis,
                value=float(votes[k]),
                second=support,
                k=k,
                image=float(x[k, 4]),
                role=float(role[k]),
                stop=float(ends[k]),
            )
        )
    details = {}
    for i, q in enumerate(lines, n):
        agreement = parent.parent.parent.support(paths[i], p) if n else np.empty(0)
        details[q["id"]] = dict(
            outlet=float(norm(paths[i][:, None] - pts[reflex], axis=2).min(initial=20)),
            joint=float(normed[i]),
            role=float(role[i]),
            stop=float(ends[i]),
            peer=float(np.max(agreement * normed[:n], initial=0)),
            image=float(x[i, 4]),
        )
    return choices, details


def tip_line(line, pt, g):
    seg = np.asarray(line["points"]) * g
    return seg if norm(seg[0] - pt) < norm(seg[-1] - pt) else seg[::-1]


def match_corner(c, q, g, tolerance=0.46):
    s, t = tip_line(q, c["start"], g)[[0, -1]]
    return norm(s - c["start"]) < tolerance and units(t - s) @ units(c["tip"] - c["start"]) > 0.9


def fresh(graph, remove, add, seams):
    return {
        **graph,
        "lines": [q for q in graph["lines"] if q["id"] not in remove] + add,
        "visibleSeams": seams,
    }


def clean_line(v, points, score):
    q = {k: w for k, w in v.items() if k not in ("reviewOnly", "reviewReason", "possibleKind")}
    return {
        **q,
        "points": points,
        "kind": "valley",
        "source": "pitch intersection",
        "score": round(score, 5),
    }


def splice(graph, shape, g, opts):
    """Merge fragments only through a free, degree-two point. Never bridge a gap."""
    valleys = base.previous(graph)
    if len(valleys) < 2 or graph.get("roofFaces"):
        return graph
    for i, q in enumerate(valleys):
        for r in valleys[:i]:
            v, w = (np.array(z["points"]) * g for z in (q, r))
            dist = norm(v[:, None] - w, axis=2)
            if dist.min() > 0.001:
                continue
            a, b = np.unravel_index(dist.argmin(), dist.shape)
            path = np.array([v[1 - a], w[1 - b]])
            if units(v[1 - a] - v[a]) @ units(w[1 - b] - w[b]) > -0.998:
                continue
            if any(
                Point(v[a] / g).distance(LineString(z["points"])) * g < 0.12
                for z in graph["lines"] + graph.get("visibleSeams", [])
                if z not in (q, r)
            ):
                continue
            for c in opts:
                if c["value"] < 0.72 or c["second"] < 0.5:
                    continue
                fit = np.array([c["start"], c["tip"]])
                if min(norm(path - target, axis=1).max() for target in (fit, fit[::-1])) > 0.65:
                    continue
                free = all(
                    LineString(z["points"]).distance(Point(fit[0] / g)) * g > 0.6
                    for z in graph["lines"]
                    if z not in (q, r)
                )
                if free:
                    path[norm(path - fit[0], axis=1).argmin()] = fit[0]
                vnew = clean_line(q, (path / g).tolist(), c["value"])
                result = fresh(graph, {q["id"], r["id"]}, [vnew], graph.get("visibleSeams", []))
                if parent.legal(result["lines"], {q["id"]}, shape, g):
                    return result
    return graph


def hip_end(lines, q, node, g):
    """An eave step cannot by itself turn half of a hipped end into a valley."""
    _, foot = tip_line(q, node, g)
    radius = norm(foot - node)
    if radius < 0.5:
        return False
    first = units(foot - node)
    partners = []
    crests = []
    for other in lines:
        if other is q or len(other["points"]) != 2:
            continue
        tip, end = tip_line(other, node, g)
        if norm(tip - node) > 0.08 or norm(end - node) < 0.4:
            continue
        arm = units(end - node)
        if other["kind"] == "ridge":
            crests.append(arm)
        if (
            other["kind"] == "hip"
            and abs(first @ arm) < 0.35
            and 0.62 < norm(end - node) / radius < 1.62
        ):
            partners.append(arm)
    # The two hips meet across the axis of the departing ridge.
    return any(units(first + mate) @ ridge < -0.966 for mate in partners for ridge in crests)


def anchored(graph, shape, g, c):
    """Restore a face boundary that was left untyped, or a hip starting
    at the inside corner of a return. Never add a coinciding second edge."""
    seams = graph.get("visibleSeams", [])
    options = [q for q in seams if q.get("possibleKind") == "valley" and q.get("faces")]
    options.extend(q for q in graph["lines"] if q["kind"] == "hip" and q.get("faces"))
    for q in options:
        if len(q["points"]) != 2 or not match_corner(c, q, g, 0.26):
            continue
        a, b = tip_line(q, c["start"], g)
        if q["kind"] == "hip" and hip_end(graph["lines"], q, b, g):
            continue
        d = units(b - a)
        if d @ c["axis"] < 0.972:
            continue
        # A hip of the next roof can run on the same axis beyond a T.
        # Split the untyped seam there, leaving its far end unclassified.
        links = []
        for j in graph["lines"]:
            if j is q or j["kind"] != "ridge":
                continue
            for pt in np.asarray(j["points"]) * g:
                t = np.dot(pt - a, d)
                if 1.3 < t < norm(b - a) - 0.5 and norm(pt - (a + d * t)) < 0.02:
                    links.append((t, pt))
        remain = []
        stop = b
        if links and q in seams:
            stop = min(links, key=lambda j: j[0])[1]
            remain = [
                {**q, "id": q["id"] + "-remainder", "points": (np.array([stop, b]) / g).tolist()}
            ]
        error = norm(stop - c["tip"])
        if q["kind"] == "hip":
            if error > 1.45 or c["role"] < 0.5 or c["stop"] < 0.14:
                continue
        elif error > 0.8:
            continue
        # Weakly visible valleys must join a real ridge and another
        # pitched plane or have a second arm on this same ridge end.
        arms = []
        adjacent = []
        for v in graph["lines"] + seams:
            if v is q or (v not in graph["lines"] and not v.get("faces")):
                continue
            if norm(np.asarray(v["points"]) * g - stop, axis=1).min() < 0.045:
                arms.append(v["kind"])
                adjacent.append(v)
        if q in seams and ("ridge" not in arms or len(arms) < 2):
            continue
        if not arms:
            continue
        if q in seams:
            if min(LineString(v["points"]).length * g for v in adjacent) < 0.38:
                continue
            paired = any(
                v["kind"] == "valley" or v.get("possibleKind") == "valley" for v in adjacent
            )
            if c["value"] < 0.39 and not paired:
                continue
        if q["kind"] == "hip" and not shape.buffer(1e-5).covers(LineString(q["points"])):
            a = c["start"]
        new = clean_line(q, [(a / g).tolist(), (stop / g).tolist()], c["value"])
        result = fresh(graph, {q["id"]}, [new], [v for v in seams if v is not q] + remain)
        if parent.legal(result["lines"], {q["id"]}, shape, g):
            return result
    return graph


def open_end(graph, shape, g, c, q):
    # Only join the visible fold to a genuine inside corner of this face.
    cell = next((f for f in graph.get("roofFaces", []) if f["id"] == q.get("openInFace")), None)
    if not cell:
        return graph
    old, tip = tip_line(q, c["start"], g)
    pt = c["start"]
    if not 0.35 < norm(old - pt) < 0.95 or norm(tip - c["tip"]) > 0.95:
        return graph
    if any(
        norm(np.array(v["points"]) * g - old, axis=1).min() < 0.12
        for v in graph["lines"]
        if v is not q
    ):
        return graph
    region = Polygon(cell["ring"], cell.get("holes", []))
    path = np.array([pt, tip]) / g
    if not region.buffer(0.001 / g).covers(LineString(path)):
        return graph
    merged = clean_line(q, path.tolist(), c["value"])
    proposal = fresh(graph, {q["id"]}, [merged], graph.get("visibleSeams", []))
    return proposal if parent.legal(proposal["lines"], {q["id"]}, shape, g) else graph


def split_edge(graph, shape, g, c, q):
    """Move a valley in the union of its two incident faces to first
    contact with their outer boundary. Shared ridges are never crossed."""
    from shapely import set_precision
    from shapely.ops import split

    cells = [v for v in graph.get("roofFaces", []) if v["id"] in q.get("faces", [])]
    if len(cells) != 2:
        return graph
    polygons = [Polygon(f["ring"], f.get("holes", [])) for f in cells]
    if any(not z.is_valid for z in polygons):
        return graph
    united = unary_union([set_precision(z, 1e-5) for z in polygons])
    if united.geom_type != "Polygon" or not united.is_valid:
        return graph
    pt = c["start"]
    a, b = tip_line(q, pt, g)
    mate = None
    if c["value"] > 0.80 and c["image"] > 0.25:
        # The other arm can reveal a stop beyond the nearer hip.
        for other in base.previous(graph):
            if other is q:
                continue
            for node in np.array(other["points"]) * g:
                if (
                    norm(node - c["tip"]) < 0.92
                    and norm(node - b) > 0.6
                    and norm(node - pt) > norm(b - a) + 0.4
                    and Point(node / g).distance(united.boundary) * g < 0.001
                    and abs(
                        units(node - pt) @ units(np.diff(np.asarray(other["points"]), axis=0)[0])
                    )
                    < 0.28
                ):
                    mate = node
    if norm(pt - a) > (0.42 if mate is not None else 0.16) or norm(b - c["tip"]) < 0.34:
        return graph
    tip = c["tip"] if mate is None else mate
    if mate is not None:
        a = pt
    vec = units(tip - pt)
    cut = LineString([(pt - vec * 0.02) / g, (tip + vec * 1.8) / g])
    parts = united.intersection(cut)
    for part in getattr(parts, "geoms", [parts]):
        if part.geom_type != "LineString" or part.is_empty:
            continue
        end = np.array(part.coords[-1]) * g
        if norm(np.array(part.coords[0]) * g - pt) > 0.035 or norm(end - tip) > (
            0.65 if mate is None else 0.01
        ):
            continue
        if norm(end - b) < 0.3 or norm(end - pt) < 1.45:
            continue
        # A new stop must meet an existing fold, with the eave at
        # the other end. Do not leave the far end of a crease hanging.
        links = [v for v in graph["lines"] if v is not q and v["kind"] in ("ridge", "hip")]
        if mate is None and not any(
            Point(end / g).distance(LineString(v["points"])) * g < 0.025 for v in links
        ):
            continue
        if sum(norm(np.asarray(v["points"]) * g - b, axis=1).min() < 0.02 for v in links) == 1:
            continue
        if c["value"] < 0.55 and not any(
            v["kind"] == "ridge" and Point(end / g).distance(LineString(v["points"])) * g < 0.025
            for v in links
        ):
            continue
        pieces = list(split(united, cut).geoms)
        if len(pieces) != 2 or min(v.area * g * g for v in pieces) < 0.25:
            continue
        if (
            pieces[0].intersection(polygons[0]).area + pieces[1].intersection(polygons[1]).area
            < pieces[1].intersection(polygons[0]).area + pieces[0].intersection(polygons[1]).area
        ):
            pieces.reverse()
        if any(
            a0.intersection(b0).area < 0.45 * a0.area
            for a0, b0 in zip(polygons, pieces, strict=True)
        ):
            continue
        changed = {}
        for f, z in zip(cells, pieces, strict=True):
            changed[f["id"]] = {
                **f,
                "ring": np.array(z.exterior.coords[:-1]).tolist(),
                "holes": [np.array(h.coords[:-1]).tolist() for h in z.interiors],
                "areaM2": round(z.area * g * g, 4),
            }
        # Pull back by less than a millimetre only for floating-point
        # cross-through at a shared boundary.
        new = clean_line(q, [a.tolist(), end.tolist()], c["value"])
        for epsilon in (0.0, 0.00005):
            new["points"] = [(a / g).tolist(), ((end - epsilon * vec) / g).tolist()]
            result = fresh(graph, {q["id"]}, [new], graph.get("visibleSeams", []))
            if parent.legal(result["lines"], {q["id"]}, shape, g):

                def relink(v, changed=changed, pieces=pieces):
                    if v["id"] == q["id"] or not v.get("faces"):
                        return v
                    ids = v["faces"]
                    for j, key in enumerate(changed):
                        if key in ids and pieces[1 - j].boundary.buffer(0.001).covers(
                            LineString(v["points"])
                        ):
                            other = list(changed)[1 - j]
                            if other not in ids:
                                return {**v, "faces": [other if x == key else x for x in ids]}
                    return v

                return {
                    **result,
                    "roofFaces": [changed.get(v["id"], v) for v in graph["roofFaces"]],
                    "lines": [relink(v) for v in result["lines"]],
                    "visibleSeams": [relink(v) for v in result["visibleSeams"]],
                }
    return graph


def slide(graph, shape, g, c, q, details, intersection=None):
    """Allow one shared junction to move, taking every incident fold,
    face vertex, intermediate collinear vertex and apex with it."""
    a, b = tip_line(q, c["start"], g)
    # Only relocate an interior junction with a weak original stop.
    if intersection is None and (
        not q.get("faces")
        or norm(a - c["start"]) > 0.42
        or details[q["id"]]["stop"] > 0.30
        or norm(b - c["tip"]) > 2.15
    ):
        return graph
    edges = graph["lines"] + graph.get("visibleSeams", [])
    connected = []
    for v in edges:
        if v is q:
            continue
        if v.get("reviewOnly") and not v.get("faces"):
            continue
        path = np.array(v["points"]) * g
        if norm(path - b, axis=1).min() < 0.015:
            if len(path) != 2:
                return graph
            connected.append(v)
        elif LineString(path).distance(Point(b)) < 0.025:
            return graph
    if not 2 <= len(connected) <= 3:
        return graph
    if intersection is None and not any(v["kind"] in ("ridge", "hip") for v in connected):
        return graph
    if intersection is not None and any(v["kind"] != "unclassified" for v in connected):
        return graph
    # The re-entrant angle constrains direction even in shadow.
    start = c["start"]
    run = norm(c["tip"] - start)
    target = start + run * units(0.65 * c["axis"] + 0.35 * units(c["tip"] - start))
    if intersection is not None:
        target = intersection
    if norm(target - b) < 0.18 or shape.boundary.distance(Point(target / g)) * g < 0.4:
        return graph
    anchors = [a]
    for v in connected:
        end = tip_line(v, b, g)[1]
        if norm(end - target) < 0.14 or (
            intersection is None and units(end - target) @ units(end - b) < 0.90
        ):
            return graph
        anchors.append(end)
    # Do not move the fixed eave end unless it is free to reach its notch.
    if intersection is None and norm(start - a) > 0.01:
        return graph

    def relocate(points):
        pts = np.asarray(points, dtype=float) * g
        out = pts.copy()
        for end in anchors:
            v = b - end
            t = (pts - end) @ v / (v @ v)
            close = (t >= 0) & (t <= 1) & (norm(pts - end - t[:, None] * v, axis=1) < 0.002)
            out[close] += t[close, None] * (target - b)
        out[norm(pts - b, axis=1) < 0.015] = target
        return (out / g).tolist()

    changed = {v["id"] for v in [q, *connected]}

    def move(v):
        return {**v, "points": relocate(v["points"])} if v["id"] in changed else v

    lines = [move(v) for v in graph["lines"]]
    seams = [move(v) for v in graph.get("visibleSeams", [])]
    if not parent.legal(lines + [v for v in seams if v.get("faces")], changed, shape, g):
        return graph
    faces = []
    before = []
    after = []
    for f in graph["roofFaces"]:
        ring = relocate(f["ring"])
        cell = Polygon(ring, f.get("holes", []))
        prior = Polygon(f["ring"], f.get("holes", []))
        if not cell.is_valid or not prior.is_valid or cell.area < 0.5 * prior.area:
            return graph
        if cell.equals_exact(prior, 1e-6):
            faces.append(f)
        else:
            before.append(prior)
            after.append(cell)
            faces.append({**f, "ring": ring, "areaM2": round(cell.area * g * g, 4)})
    if (
        not before
        or unary_union(before).symmetric_difference(unary_union(after)).area * g * g > 0.001
    ):
        return graph
    if abs(sum(z.area for z in before) - sum(z.area for z in after)) * g * g > 0.001:
        return graph
    apexes = [{**p, "point": relocate([p["point"]])[0]} for p in graph.get("apexes", [])]
    return {**graph, "lines": lines, "visibleSeams": seams, "roofFaces": faces, "apexes": apexes}


def paired_node(graph, shape, g, c, q, choices, details):
    """Intersect the bisectors of two confirmed eaves before moving a
    provisional connection. Commit the adjustment only as a complete pair."""
    if c["value"] < 0.8 or c["image"] < 0.25:
        return graph
    for other in base.previous(graph):
        if other is q:
            continue
        for peer in choices:
            if peer is c or peer["value"] < 0.65 or not match_corner(peer, other, g):
                continue
            _, original = tip_line(other, peer["start"], g)
            if norm(original - c["tip"]) > 0.92 or abs(c["axis"] @ peer["axis"]) > 0.16:
                continue
            a, b = c["start"], peer["start"]
            node = parent.intersection(
                np.array([a, a + c["axis"]]), np.array([b, b + peer["axis"]])
            )
            if node is None or norm(node - original) > 0.75 or norm(node - peer["tip"]) > 1.25:
                continue
            revised = slide(graph, shape, g, peer, other, details, intersection=node)
            if revised is graph:
                continue
            cut = split_edge(revised, shape, g, {**c, "tip": node}, q)
            if cut is not revised:
                return cut
    return graph


def recheck(graph, details, choices, threshold, g):
    # A low score alone is insufficient. An angularly coincident
    # second valley leaving the SAME outlet competes for one role.
    seams = list(graph.get("visibleSeams", []))
    removed = set()
    for q in base.previous(graph):
        score = details[q["id"]]
        if max(score["joint"], score["peer"]) >= threshold:
            continue
        path = np.asarray(q["points"]) * g
        other = [v for v in base.previous(graph) if v is not q and v["id"] not in removed]
        if (
            not q.get("source")
            and score["outlet"] > 0.7
            and score["image"] < 0.05
            and max(score["role"], score["stop"], score["peer"]) < 0.12
            and not any(
                norm(np.array(v["points"]) * g - path[:, None], axis=2).min() < 0.3 for v in other
            )
        ):
            removed.add(q["id"])
            seams.append(
                {
                    **q,
                    "kind": "unclassified",
                    "possibleKind": "valley",
                    "reviewOnly": True,
                    "reviewReason": "Isolated boundary with no supported valley outlet or meeting arm.",
                }
            )
            continue
        for v in other:
            prior = details[v["id"]]
            if prior["joint"] < score["joint"] + 0.12:
                continue
            d = norm(path[:, None] - np.asarray(v["points"]) * g, axis=2)
            if d.min() > 0.42:
                continue
            k = d.min(1).argmin()
            a, b = tip_line(v, path[k], g)
            if units(b - a) @ units(path[1 - k] - path[k]) < 0.977:
                continue
            removed.add(q["id"])
            seams.append(
                {
                    **q,
                    "kind": "unclassified",
                    "possibleKind": "valley",
                    "reviewOnly": True,
                    "reviewReason": "Another stronger valley follows the same outlet.",
                }
            )
            break
    return fresh(graph, removed, [], seams) if removed else graph


def apply(graph, shape, g, choices, details, policy):
    current = splice(graph, shape, g, choices)
    if graph.get("roofForm", {}).get("family") == "pitched":
        current = recheck(current, details, choices, policy["weak"], g)
        for c in sorted(choices, key=lambda c: -c["value"]):
            if (c["second"] < 0.10 and c["value"] < 0.83) or c["value"] < policy["joint"]:
                continue
            existing = [q for q in base.previous(current) if match_corner(c, q, g, 0.95)]
            if len(existing) > 1:
                existing = [q for q in existing if match_corner(c, q, g, 0.24)]
            if existing:
                if len(existing) != 1:
                    continue
                q = existing[0]
                if q.get("openInFace"):
                    current = open_end(current, shape, g, c, q)
                elif (
                    c["value"] >= policy["refit"]
                    or (
                        c["role"] > 0.48
                        and c["second"] > 0.19
                        and details.get(q["id"], {}).get("joint", 1) < 0.105
                    )
                ) and details.get(q["id"], {}).get("stop", 1) < 0.32:
                    trial = paired_node(current, shape, g, c, q, choices, details)
                    if trial is current:
                        trial = split_edge(current, shape, g, c, q)
                    if trial is current and c["value"] > 0.72 and c["second"] > 0.52:
                        trial = slide(current, shape, g, c, q, details)
                    current = trial
                continue
            proposed = anchored(current, shape, g, c)
            if proposed is not current:
                current = proposed
            elif (
                c["value"] >= policy["add"]
                and c["second"] > 0.55
                and c["image"] > 0.18
                and current.get("roofFaces")
            ):
                path = np.array([c["start"], c["tip"]])
                proposal = parent.parent.place(current, shape, g, path, c["value"])
                if proposal is not None:
                    drawn = tip_line(proposal["lines"][-1], c["start"], g)
                    if norm(drawn - path, axis=1).max() <= 0.22:
                        current = proposal
    if current is graph:
        return graph
    old = {v["id"]: v for v in graph["lines"]}
    drawn = {q["id"]: q.get("score") for q in current["lines"] if q["id"] not in old}
    fitted = [q["id"] for q in current["lines"] if q["id"] in old and old[q["id"]] != q]
    gone = {v: details[v]["joint"] for v in old.keys() - {q["id"] for q in current["lines"]}}
    info = dict(version=VERSION, drawn=drawn, fitted=fitted, review=gone)
    return {
        **current,
        "faceAudit": {
            **current.get("faceAudit", {}),
            "status": "needs review",
            "uncertainBoundaries": len(current.get("visibleSeams", [])),
        },
        "valleyStops": info,
    }


def revise(graph, photo, shape, g):
    if not eligible(graph, shape, g):
        return graph
    if graph["roofForm"]["family"] == "pitched":
        alternative = crossed(graph, photo, shape, g)
        if alternative:
            return alternative
    elif len(base.previous(graph)) < 2 or graph.get("roofFaces"):
        return graph
    card, w = weights()
    data = evidence(graph, photo, shape, g, w)
    return apply(graph, shape, g, *data, card["policy"]) if data is not None else graph


def drawing(graph, photo, roof, g):
    before = parent.drawing(graph, photo, roof, g)
    return revise(before, photo, base.first.active(roof, before), g)


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    trial = include_wing_spans == "valley-stops"
    before = parent.for_scene(
        root,
        scene,
        photo,
        roof,
        g,
        graph,
        include_wing_spans="pitch-meetings" if trial else include_wing_spans,
        **options,
    )
    if not trial or options.get("lock_eave"):
        return before
    return revise(before, photo, base.first.active(roof, before), g)
