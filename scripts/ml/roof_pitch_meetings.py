"""Construct valley spans between meeting pitches, then fit supported seams to native pixels."""

import json
from functools import cache
from hashlib import sha256

import cv2
import numpy as np
from shapely import covers, linestrings
from shapely.affinity import scale
from shapely.geometry import LineString, Point, Polygon

from . import roof_valley_release as parent
from .intersecting_pitch_evidence import corners, cross, observed, units
from .roof_terrace_evidence import RoofImage

VERSION = "pitch-meetings-v1"
MODEL = parent.MODEL.with_name(VERSION)
base = parent.base
EMPTY = base.first.EMPTY


def lengths(p):
    return np.linalg.norm(p[:, 1] - p[:, 0], axis=1)


def orientation(view, v):
    return np.abs(np.sin(2 * (np.arctan2(v[..., 1], v[..., 0]) - view.axis)))


def distinct(paths, band):
    keys = np.rint(paths / band).astype(int)
    back = (keys[:, 0, 0] > keys[:, 1, 0]) | (
        (keys[:, 0, 0] == keys[:, 1, 0]) & (keys[:, 0, 1] > keys[:, 1, 1])
    )
    keys[back] = keys[back, ::-1]
    return np.sort(np.unique(keys.reshape(-1, 4), axis=0, return_index=True)[1])


def rays(view, shape, geometry, edges, nodes):
    """Shoot inward from eave returns. Intersect with transverse creases,
    other roof corner bisectors and projected half-widths of smaller wings."""
    pts, axes, inside, widths = geometry
    packs = []
    if not len(pts):
        return EMPTY
    starters = pts[inside]
    dirs = axes[inside]
    # Stop at the depth of a neighbouring hip or a transverse ridge.
    if len(starters):
        for start, axis, sides in zip(starters, dirs, widths[inside], strict=True):
            other = units(edges[:, 1] - edges[:, 0])
            den = cross(axis, other)
            u = np.flatnonzero(abs(den) > 0.4)
            d = edges[u, 0] - start
            t = cross(d, other[u]) / den[u]
            off = cross(d, axis) / den[u]
            good = (off > -0.65) & (off < lengths(edges)[u] + 0.65) & (t > 1.0) & (t < 15.0)
            lengths_to_stop = t[good]
            b = np.flatnonzero(abs(cross(axis, axes)) > 0.45)
            den = cross(axis, axes[b])
            tip = cross(pts[b] - start, axes[b]) / den
            run = cross(pts[b] - start, axis) / den
            valid = (run > 0.6) & (tip > 1.0) & (tip < 15.0)
            # Opposing eaves contribute equal depth at the crest of an
            # equal-pitch wing. Also test a measured image junction directly.
            points = np.concatenate((nodes, edges.reshape(-1, 2)))
            axial = (points - start) @ axis
            lateral = abs(cross(points - start, axis))
            cost = lateral + 0.015 * abs(axial - 4)
            good = (axial > 1) & (axial < 15) & (lateral < np.minimum(0.32 + 0.28 * axial, 1.4))
            idx = np.flatnonzero(good)
            idx = idx[np.argsort(cost[idx])[:12]]
            spans = np.r_[tip[valid], lengths_to_stop, sides / np.sqrt(2.0), axial[idx]]
            ends = np.vstack((points[idx], start + spans[:, None] * axis))
            if len(ends):
                packs.append(np.stack((np.broadcast_to(start, ends.shape), ends), axis=1))
    if not packs:
        return EMPTY
    return np.concatenate(packs)


def meetings(view, edges, nodes, pts):
    """Join two independently observed pitch breaks at one common elbow."""
    if not len(edges):
        return EMPTY
    vectors = edges[:, 1] - edges[:, 0]
    size = lengths(edges)
    unit = units(vectors)
    near = np.vstack((nodes, edges.reshape(-1, 2), pts))
    # Prefer intersections with direction changes rather than a re-sampled
    # point on the same segment. Allow an occluded middle.
    a, b = np.triu_indices(len(edges), 1)
    cos = np.abs((unit[a] * unit[b]).sum(1))
    keep = cos < 0.87
    a, b = a[keep], b[keep]
    delta = edges[b, 0] - edges[a, 0]
    den = cross(unit[a], unit[b])
    ta = cross(delta, unit[b]) / den
    tb = cross(delta, unit[a]) / den
    ga, gb = np.minimum(abs(ta), abs(ta - size[a])), np.minimum(abs(tb), abs(tb - size[b]))
    joint = edges[a, 0] + ta[:, None] * unit[a]
    good = (ga < 1.45) & (gb < 1.45) & (np.minimum(ga, gb) < 0.65)
    weight = np.minimum(size[a], size[b]) / (0.4 + ga + gb)
    sel = np.argsort(-weight * good)[:100]
    sel = sel[good[sel]]
    packs = []
    for k, t in ((a, ta), (b, tb)):
        i = k[sel]
        end = (t[sel] < size[i] * 0.5).astype(int)
        packs.append(np.stack([joint[sel], edges[i, end]], axis=1))
    # A pitch can disappear in shade. Pair its two observed corners across
    # the gap before asking the image model which interpretation fits.
    if len(nodes):
        a, b = np.triu_indices(len(nodes), 1)
        arm = nodes[b] - nodes[a]
        span = np.linalg.norm(arm, axis=1)
        diag = orientation(view, arm)
        ok = (span >= 1.1) & (span <= 12) & (diag > 0.85)
        pref = diag - 0.002 * (a + b)
        sel = np.argsort(-pref * ok)[:72]
        sel = sel[ok[sel]]
        packs.append(np.stack((nodes[a[sel]], nodes[b[sel]]), axis=1))
    if len(near) and len(edges):
        # Complete across an obscured tip to the best off-axis endpoint.
        for end in (0, 1):
            delta = near[None] - edges[:, end, None]
            along = (delta * unit[:, None]).sum(2) * (2 * end - 1)
            cost = abs(cross(delta, unit[:, None])) + 0.14 * abs(along)
            allowed = (along > 0.42) & (along < 3.5) & (cost < 0.86)
            i = np.flatnonzero(allowed.any(1))
            k = np.where(allowed, cost, np.inf).argmin(1)
            packs.append(np.stack([edges[i, 1 - end], near[k[i]]], axis=1))
    return np.concatenate(packs)


def geometry(photo, roof, g):
    view = RoofImage(photo, roof, g)
    shape = scale(roof, xfact=g, yfact=g, origin=(0, 0))
    rim = np.concatenate(
        [
            np.stack([r.coords[:-1], r.coords[1:]], axis=1)
            for r in [shape.exterior, *shape.interiors]
        ]
    )
    geom = corners(shape)
    edges = base.strands(view, g)
    native, nodes = observed(view, g)
    edges = np.concatenate((edges, native))
    if len(edges):
        edges = edges[distinct(edges, 0.27)][:105]
    return view, shape, rim, geom, edges, nodes


def generate(data):
    view, shape, rim, geom, edges, nodes = data
    pts, _, inside, _ = geom
    p = np.concatenate(
        [rays(view, shape, geom, edges, nodes), meetings(view, edges, nodes, pts[inside]), edges]
    )
    if not len(p):
        return EMPTY
    size = lengths(p)
    p = p[(size >= 1.05) & (size < 17)]
    if not len(p):
        return EMPTY
    p = p[distinct(p, 0.18)]
    safe = shape.buffer(0.002)
    p = p[covers(safe, linestrings(p))]
    if not len(p):
        return EMPTY
    # Preserve short joining segments near the perimeter, but discard eaves.
    feet, gap = base.first.nearest_rim(p.mean(1), rim)
    p = p[gap > 0.22]
    if len(p) > 380:
        strength = orientation(view, p[:, 1] - p[:, 0])
        prior = np.argsort(-strength + 0.0008 * np.arange(len(p)), kind="stable")
        p = p[prior[:380]]
    return p


def features(photo, g, paths, data):
    view, _, rim, (pts, axes, inside, widths), edges, nodes = data
    x = base.describe(view, g, paths, edges, rim, pts, axes, inside, nodes)
    colour = parent.strip(photo, g, paths)
    d = paths[:, 1] - paths[:, 0]
    u = units(d)
    cols = []
    # How much evidence supports each half of this same crease? Is the
    # meeting arm on an adjacent plane or merely collinear with this ray?
    if len(edges):
        vec = units(edges[:, 1] - edges[:, 0])
        a = abs(u @ vec.T)
        rel = edges[None] - paths[:, None, :1]
        lateral = abs(cross(rel, u[:, None, None])).mean(2)
        along = (rel * u[:, None, None]).sum(3) / lengths(paths)[:, None, None]
        lo, hi = along.min(2), along.max(2)
        weight = np.exp(-lateral / 0.35 - (1 - a) / 0.035)
        halves = []
        for start in (0, 0.5):
            run = (np.clip(hi, start, start + 0.5) - np.clip(lo, start, start + 0.5)) * 2
            halves.append((weight * run).max(1))
        cols.extend([np.minimum(*halves), np.maximum(*halves)])
        dist = np.linalg.norm(paths[:, :, None, None] - edges[None, None], axis=4).min(3)
        near = np.exp(-dist / 0.5) * np.minimum(1, lengths(edges) / 2.0)
        for mask in (a < 0.22, abs(a - 0.707) < 0.13, a > 0.985):
            vote = (near * mask[:, None]).max(2)
            cols.extend([vote.min(1), vote.max(1)])
    else:
        cols = [np.zeros(len(paths))] * 8
    # Bisector support at the lower end and disagreement between two planes.
    cols.extend(
        [
            x[:, 2] / x[:, 0],
            x[:, 3] / x[:, 0],
            (x[:, 3] - x[:, 2]) / x[:, 0],
            x[:, 0] / np.maximum(0.15, x[:, 7]),
        ]
    )
    return np.column_stack([x, colour, *cols]).astype("f4")


def bank(photo, roof, g):
    data = geometry(photo, roof, g)
    p = generate(data)
    if not len(p):
        return p, None
    return p, features(photo, g, p, data)


@cache
def weights():
    data = MODEL.with_suffix(".npz")
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    if (
        card["version"] != VERSION
        or sha256(data.read_bytes()).hexdigest() != card["sha256"]
        or card["parent"] != parent.registered()[0]["sha256"]
    ):
        raise ValueError("Unregistered pitch weights")
    with np.load(data, allow_pickle=False) as a:
        return card, dict(a)


def eligible(graph, shape, g):
    return (
        not graph.get("pitchMeetings")
        and not graph.get("canopyEave")
        and base.active({**graph, "interiorValleys": None}, shape, g)
        and graph.get("roofForm", {}).get("family") == "pitched"
        and not any(
            base.wings.protected(q) for q in (*graph["lines"], *graph.get("visibleSeams", []))
        )
    )


def evidence(photo, shape, g, graph, w):
    data = geometry(photo, shape, g)
    proposed = generate(data)
    existing = base.previous(graph)
    p = np.vstack([proposed, np.array([q["points"] for q in existing]).reshape(-1, 2, 2) * g])
    n = len(proposed)
    if not len(p):
        return p, [], []
    x = features(photo, g, p, data)
    probability = parent.probability(x, w)
    nodes = (
        np.array(
            [
                q["points"]
                for q in graph["lines"]
                if q["kind"] in ("ridge", "hip") and len(q["points"]) == 2
            ]
        ).reshape(-1, 2)
        * g
    )
    rows, old = [], []
    for i in np.r_[np.flatnonzero(probability[:n] > 0.07), np.arange(n, len(p), dtype=int)]:
        value = float(probability[i])
        if i >= n:
            line = p[i]
        else:
            trial = parent.place(graph, shape, g, p[i], value)
            if trial is None:
                continue
            line = np.array(trial["lines"][-1]["points"]) * g
        d = np.linalg.norm(line[0] - line[1])
        a = parent.parent.support(line, p[:n]) if n else np.empty(0)
        if i < n:
            a[i] = 0
        peer = float(np.max(a * probability[:n], initial=0))
        image = float(np.max(a * x[:n, 4], initial=0))
        stop = (
            np.linalg.norm(line[:, None] - nodes[None], axis=2).min(1)
            if len(nodes)
            else np.full(2, 25.0)
        )
        _, rim = base.first.nearest_rim(line, data[2])
        joined = np.minimum(stop, rim)
        item = dict(
            k=int(i),
            line=line.tolist(),
            score=value,
            other=peer,
            image=image,
            length=float(d),
            retained=float(d / x[i, 0]),
            tip=float(joined.min()),
            gap=float(joined.max()),
            diag=float(x[i, 1]),
            support=float(x[i, 4]),
            strength=float(x[i, 5]),
            eave=float(rim.min()),
            node=float(x[i, 14]),
            reflex=float(x[i, 18]),
            convex=float(x[i, 20]),
            far=float(x[i, 21]),
            confidence=float(x[i, -12]),
            both=float(x[i, -10]),
            connector=float(x[i, -9]),
        )
        if i < n:
            rows.append(item)
        else:
            m = existing[i - n]
            old.append(
                dict(item, id=m["id"], source=m.get("source", ""), fixed=bool(m.get("faces")))
            )
    return p, rows, old


def scan(rgb, g, points, limit=0.45):
    """Search parallel profiles at native resolution. Return the shift at
    each end. A persistent cap or flashing competes with a plane colour step."""
    a, b = np.asarray(points, dtype=float)
    d = b - a
    length = np.linalg.norm(d) * g
    normal = units(d)[::-1] * [-1, 1]
    t = np.linspace(0.085, 0.915, 31)
    step = min(0.025, g / 4)
    n = int(limit / step)
    offsets = np.arange(-n, n + 1) * step
    delta = max(0.115, g)
    heads = np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
    heads = heads[abs(heads[:, 0] - heads[:, 1]) <= min(0.6, 0.16 * length)]
    locations = heads[:, :1] * (1 - t) + heads[:, 1:] * t
    xy = a + t[:, None] * d + locations[:, :, None] * normal / g

    def sample(s):
        return cv2.remap(
            rgb,
            (xy + normal * (s / g)).astype("f4"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype("f4")

    left, m, r = sample(-delta), sample(0), sample(delta)
    edge = r - left
    # A bright centre with two darker sides estimates the crease itself,
    # not either of the two much stronger flanking gradients.
    bright = np.minimum((m - left).mean(2), (m - r).mean(2))
    dark = np.minimum((left - m).mean(2), (r - m).mean(2))

    def robust(z):
        return np.mean(np.clip(z, -60, 60), axis=1)

    stepfit = np.linalg.norm(np.mean(np.clip(edge, -75, 75), axis=1), axis=1) / np.sqrt(3)
    cap = np.maximum(robust(bright), robust(dark))
    response = np.maximum(stepfit, 2.1 * cap)
    score = response - 7 * np.mean(abs(heads), axis=1) - 5 * abs(heads[:, 0] - heads[:, 1])
    k = score.argmax()
    base_score = float(response[(heads == 0).all(1)][0])
    offset = heads[k]
    return dict(
        points=np.array(points) + offset[:, None] * normal / g,
        offset=offset,
        normal=normal,
        before=base_score,
        after=float(response[k]),
        gain=float(score[k] - base_score),
        cap=bool(2.1 * cap[k] > stepfit[k]),
    )


def intersection(a, b):
    v, w = a[1] - a[0], b[1] - b[0]
    if abs(cross(units(v), units(w))) < 0.25:
        return None
    return a[0] + v * cross(b[0] - a[0], w) / cross(v, w)


def seam(graph, photo, g, roof):
    """Two arms in the same face must use a common
    elbow. Keep the entire span inside its actual face."""

    open_lines = [q for q in base.previous(graph) if q.get("openInFace") and not q.get("faces")]
    if not open_lines:
        return graph
    rgb = np.asarray(photo.convert("RGB"))
    modified = {}
    for face in graph["roofFaces"]:
        folds = [q for q in open_lines if q["openInFace"] == face["id"]]
        if len(folds) != 2:
            continue
        region = Polygon(face["ring"], face.get("holes", []))
        if not region.is_valid:
            continue
        old = np.asarray([q["points"] for q in folds])
        if lengths(old).min() * g < 1.7:
            continue
        fitted = [scan(rgb, g, line, 0.32) for line in old]
        if max(t["gain"] for t in fitted) < 4 or min(t["after"] for t in fitted) < 15:
            continue
        paths = np.array([t["points"] for t in fitted])
        d = np.linalg.norm(old[0, :, None] - old[1, None], axis=2)
        i, j = np.unravel_index(d.argmin(), d.shape)
        if d[i, j] * g > 0.32:
            continue
        shared = intersection(*paths)
        if shared is None:
            continue
        paths[0, i] = paths[1, j] = shared
        ends = [(0, 1 - i), (1, 1 - j)]
        for i, j in ends:
            a, b = paths[i, j], paths[i, 1 - j]
            v = units(a - b)
            # Move along the line, never jog sideways to the nearest handle.
            if region.boundary.distance(Point(a)) * g < 0.58:
                ray = LineString([a - 0.48 * v / g, a + 0.6 * v / g])
                hits = ray.intersection(region.boundary)
                options = [
                    np.asarray(pt.coords[0])
                    for pt in getattr(hits, "geoms", [hits])
                    if pt.geom_type == "Point" and not pt.is_empty
                ]
                if options:
                    tip = min(options, key=lambda p: np.linalg.norm(p - old[i, j]))
                    paths[i, j] = tip - v * 1e-4 / g
        if np.max(np.linalg.norm(paths - old, axis=2)) * g > 0.63:
            continue
        if not all(region.buffer(1e-6).covers(LineString(t)) for t in paths):
            continue
        for q, t in zip(folds, paths, strict=True):
            modified[q["id"]] = t.tolist()
    if not modified:
        return graph
    lines = [
        {**q, "points": modified[q["id"]]} if q["id"] in modified else q for q in graph["lines"]
    ]
    if not legal(lines + graph.get("visibleSeams", []), modified, roof, g):
        return graph
    return {**graph, "lines": lines}


def legal(lines, changed, roof, g):
    for q in lines:
        if q["id"] not in changed:
            continue
        s = LineString(q["points"])
        if not roof.buffer(1e-5).covers(s):
            return False
        for r in lines:
            if q is r:
                continue
            edge = LineString(r["points"])
            if s.crosses(edge) or s.intersection(edge).length * g > 0.003:
                return False
    return True


def hip_fit(graph, photo, shape, g):
    """Fit a simple hipped body and an open return as one connected drawing.
    Require independent evidence on the pitched faces and at the perimeter."""

    if (
        len(shape.exterior.coords) != 5
        or shape.interiors
        or graph.get("visibleSeams")
        or len(graph.get("roofFaces", [])) != 4
        or graph.get("eaveKeypoints", {}).get("applied")
    ):
        return graph
    hips = [q for q in graph["lines"] if q["kind"] == "hip"]
    crests = [q for q in graph["lines"] if q["kind"] == "ridge"]
    folds = base.previous(graph)
    if (
        len(hips) != 4
        or len(crests) != 1
        or len(folds) != 1
        or not folds[0].get("openInFace")
        or len(graph["lines"]) != 6
        or any(len(q["points"]) != 2 for q in graph["lines"])
    ):
        return graph
    rgb = np.asarray(photo.convert("RGB"))
    corners0 = np.asarray(shape.exterior.coords[:-1])
    ridge = np.array(crests[0]["points"])
    old = np.asarray([q["points"] for q in hips])
    if lengths(old).min() * g < 2.5:
        return graph
    rim = np.stack((corners0, np.roll(corners0, -1, axis=0)), axis=1)
    slopes = [scan(rgb, g, p) for p in old]
    edges = [scan(rgb, g, p) for p in rim]
    if (
        min(t["after"] for t in slopes) < 17
        or sum(t["gain"] > 8 for t in slopes) < 3
        or sum(t["gain"] > 4 for t in edges) < 2
    ):
        return graph
    # Solve each apex from its two hips, and each tip against its two eaves.
    # Constrain the displacement of poorly observed ends.
    points = np.vstack((corners0, ridge))
    distances = np.linalg.norm(old[:, :, None] - points[None, None], axis=3)
    assigned = distances.argmin(2)
    if (
        distances.min(2).max() * g > 0.65
        or sorted(assigned.ravel()) != [0, 1, 2, 3, 4, 4, 5, 5]
        or np.any((assigned < 4).sum(1) != 1)
    ):
        return graph
    improved = []
    for j, pt in enumerate(points):
        hints = [slopes[k] for k in np.where((assigned == j).any(1))[0]]
        if j < 4:
            hints.extend([edges[j], edges[j - 1]])
        normals = np.vstack([t["normal"] for t in hints])
        target = np.array([(t["points"][0] - pt) @ t["normal"] for t in hints])
        weight = np.clip(np.array([t["after"] for t in hints]) / 30, 0.25, 1.5)
        shift = np.linalg.solve(
            (normals.T * weight) @ normals + np.eye(2) * 0.06, (normals.T * weight) @ target
        )
        improved.append(pt + shift)
    improved = np.asarray(improved)
    if np.linalg.norm(improved - points, axis=1).max() * g > 0.6:
        return graph
    ring = improved[:4]
    candidate = Polygon(ring)
    if (
        not candidate.is_valid
        or candidate.symmetric_difference(shape).area > 0.09 * shape.area
        or np.linalg.norm(improved[4] - improved[5]) * g < 0.4
    ):
        return graph
    # Rebuild the four incident faces rather than leaving a displaced overlay
    # on top of the old planes. Discard old slope metadata until refitted.
    roots = {}
    for j, k in assigned:
        if j >= 4:
            j, k = k, j
        roots[j] = k
    planes = []
    for i in range(4):
        j = (i + 1) % 4
        idx = [i, j, roots[j]] + ([roots[i]] if roots[j] != roots[i] else [])
        planes.append(improved[idx] * g)
    structural = [
        ("hip", improved[pair] * g, q.get("score", 0.5))
        for pair, q in zip(assigned, hips, strict=True)
    ]
    score = crests[0].get("score", 0.5)
    structural.append(("ridge", improved[4:] * g, score))
    proposal = parent.parent.rebuild(
        graph,
        candidate,
        g,
        planes,
        structural,
        [(pt * g, score) for pt in improved[4:]],
        "photographed hips",
    )
    if proposal is None:
        return graph
    # Carry the open crease onto its new face. Its upper point must land on
    # the fitted hip, rather than retaining the old (misregistered) endpoint.
    path = np.asarray(folds[0]["points"])
    fit = scan(rgb, g, path, 0.32)
    stripe = fit["points"] if fit["gain"] > 3 else path
    segment = LineString(stripe)
    axis = units(stripe[1] - stripe[0])
    extended = LineString([stripe[0] - 0.6 * axis / g, stripe[1] + 0.6 * axis / g])
    for face in proposal["roofFaces"]:
        cell = Polygon(face["ring"])
        if not cell.contains(segment.interpolate(0.5, normalized=True)):
            continue
        hit = extended.intersection(cell)
        if hit.geom_type != "LineString" or hit.is_empty:
            continue
        coords = np.array(hit.coords)[[0, -1]]
        if (
            np.max(np.linalg.norm(coords - stripe, axis=1)) * g > 0.595
            or min(Point(v).distance(cell.boundary) for v in coords) * g > 0.005
        ):
            continue
        coords += np.stack((axis, -axis)) * 1e-7
        line = {**folds[0], "points": coords.tolist(), "openInFace": face["id"]}
        lines = [*proposal["lines"], line]
        if not legal(lines, {line["id"]}, candidate, g):
            continue
        faces = [
            {**z, "subdivisionPending": True} if z is face else z for z in proposal["roofFaces"]
        ]
        proposal.pop("valleyLayouts", None)
        return {
            **proposal,
            "roofFaces": faces,
            "lines": lines,
            "status": "partial_trace",
            "faceAudit": {**proposal["faceAudit"], "openFolds": 1, "status": "needs review"},
            "eaveKeypoints": dict(applied=True, ring=ring.tolist(), holes=[], source=VERSION),
        }
    return graph


# An attached secondary pitch is much more likely to supply a further
# return than a plain hipped rectangle. Only count retained valley roles.
TEMPLATES = ("pitched layout for review", "gable-valley-length-v43.1")


def review_group(q):
    if q["source"] in TEMPLATES:
        return "layout"
    if q["source"] == "aerial valley placement" and not q["fixed"]:
        return "placement"
    return None


def crossed_returns(graph, shape, g, existing, options, policy):
    """Complete the two missing quadrants of two crossing gables as a pair.

    Require four actual ridges meeting at a common junction, two observed
    opposite returns, and a separately detected arm in the other direction.
    The mirrored length comes from the two existing stops, never the eaves.
    """
    ridges = [q for q in graph["lines"] if q["kind"] == "ridge" and len(q["points"]) == 2]
    if (
        len(ridges) != 4
        or len(graph["lines"]) != 6
        or len(existing) != 2
        or graph.get("visibleSeams")
        or len(graph.get("roofFaces", [])) != 4
        or len(shape.exterior.coords) != 5
        or any(Polygon(h).area * g * g > 0.025 for h in shape.interiors)
        or any(q["fixed"] or q["score"] < 0.6 or q["support"] < 0.35 for q in existing)
    ):
        return None
    crest = np.asarray([q["points"] for q in ridges]) * g
    # Find a unique common endpoint, regardless of line direction.
    seeds = crest[0]
    distance = np.linalg.norm(crest[None] - seeds[:, None, None], axis=3)
    index = np.flatnonzero(distance.min(2).max(1) < 0.001)
    if len(index) != 1:
        return None
    centre = seeds[index[0]]
    axes = crest[np.arange(4), distance[index[0]].argmax(1)] - centre
    radii = np.linalg.norm(axes, axis=1)
    if radii.min() < 2.5 or radii.max() > 1.4 * radii.min():
        return None
    u = units(axes)
    if not np.allclose(np.sort(abs(u @ u.T), axis=1), [0, 0, 1, 1], atol=0.12):
        return None
    pair = np.asarray([q["line"] for q in existing])
    r = np.linalg.norm(pair - centre, axis=2)
    tips = pair[np.arange(2), r.argmax(1)] - centre
    run = r.max(1)
    if (
        r.min(1).max() > 0.65
        or run.max() > run.min() * 1.45
        or units(tips)[0] @ units(tips)[1] > -0.97
        or run.min() < 1.8
    ):
        return None
    # Use the measured ridge directions to bisect the angles on the two
    # unoccupied sides. Both extensions must land in distinct open faces.
    across = units(tips[0] - tips[1])[::-1] * [-1, 1]
    if np.max(abs(abs(u @ across) - np.sqrt(0.5))) > 0.15:
        return None
    peers = []
    for q in options:
        seg = np.asarray(q["line"]) - centre
        if (
            q["score"] >= policy["add"]
            and q["confidence"] > 0.15
            and q["support"] > 0.25
            and abs(units(seg[1] - seg[0]) @ across) > 0.97
            and np.linalg.norm(seg, axis=1).min() < 0.72
        ):
            peers.append(q)
    if not peers:
        return None
    best = max(peers, key=lambda q: q["score"])
    radius = min(np.mean(run), radii.min() * 0.8)
    spans = np.array([[centre, centre + sign * radius * across] for sign in (-1, 1)])
    return spans, best


def add_cross(graph, shape, g, arms, guide):
    # A central four-way apex is already an endpoint of each adjacent
    # ridge. Keep that coordinate exact instead of clipping either half.
    centre = arms[0, 0] / g
    fitted = {}
    occupied = set()
    for q in base.previous(graph):
        key = q.get("openInFace")
        if not key or key in occupied:
            return None
        cell = next((f for f in graph["roofFaces"] if f["id"] == key), None)
        if not cell:
            return None
        occupied.add(key)
        pts = np.asarray(q["points"], dtype=float).copy()
        idx = np.linalg.norm(pts - centre, axis=1).argmin()
        pts[idx] = centre
        segment = LineString([centre, pts[1 - idx]])
        if not shape.covers(segment):
            parts = shape.intersection(segment)
            head = next(
                (
                    v
                    for v in getattr(parts, "geoms", [parts])
                    if v.geom_type == "LineString"
                    and not v.is_empty
                    and Point(centre).distance(v) < 1e-6
                ),
                None,
            )
            if head is None or (segment.length - head.length) * g > 0.45:
                return None
            pts[1 - idx] = centre + units(pts[1 - idx] - centre) * (head.length - 0.0001 / g)
        region = Polygon(cell["ring"], cell.get("holes", []))
        if not region.buffer(0.001 / g).covers(LineString(pts)):
            return None
        fitted[q["id"]] = pts.tolist()
    placed = {
        **graph,
        "lines": [
            {**v, "points": fitted[v["id"]]} if v["id"] in fitted else v for v in graph["lines"]
        ],
    }
    added = {}
    for span in arms:
        trial = base.insert(placed, span, shape, g, guide["score"])
        if trial is None:
            return None
        line = trial["lines"][-1]
        if not line.get("openInFace") or line["openInFace"] in occupied:
            return None
        occupied.add(line["openInFace"])
        line = {**line, "source": "crossing pitches", "points": (span / g).tolist()}
        placed = {**trial, "lines": [*trial["lines"][:-1], line]}
        added[line["id"]] = dict(score=guide["score"], index=guide["k"], geometry="opposed returns")
    if not legal(placed["lines"], set(added) | set(fitted), shape, g):
        return None
    return {**placed, "pitchMeetings": dict(version=VERSION, drawn=added, fitted=list(fitted))}


def paired_arm(graph, shape, g, choice, options, policy):
    """A new, visible V on a roof with another projection. Both arms must
    pass the independent placement test and meet on the same face."""
    a = np.asarray(choice["line"])
    if choice["confidence"] < 0.45 or choice["support"] < 0.55:
        return None
    for other in sorted(options, key=lambda v: -v["score"]):
        if (
            other["score"] < policy["add"]
            or other["support"] < 0.55
            or other["confidence"] < 0.45
            or other["other"] < 0.25
            or other["diag"] < 0.9
        ):
            continue
        b = np.asarray(other["line"])
        if abs(units(a[1] - a[0]) @ units(b[1] - b[0])) > 0.28:
            continue
        elbow = intersection(a, b)
        if elbow is None:
            continue
        d = np.linalg.norm(np.array([a, b]) - elbow, axis=2)
        if d.min(1).max() > 0.7 or d.max(1).min() < 1.8 or d.max(1).max() > 1.45 * d.max(1).min():
            continue
        result = graph
        drawn = {}
        face = None
        for n, q in enumerate([choice, other]):
            spoke = np.array([elbow, q["line"][int(d[n].argmax())]])
            trial = parent.place(result, shape, g, spoke, q["score"])
            if trial is None:
                break
            line = trial["lines"][-1]
            cell = line.get("openInFace")
            if (
                not cell
                or (face and cell != face)
                or np.max(abs(np.asarray(line["points"]) * g - spoke)) > 0.001
            ):
                break
            face = cell
            line = {**line, "points": (spoke / g).tolist(), "source": "meeting pitches"}
            result = {**trial, "lines": [*trial["lines"][:-1], line]}
            drawn[line["id"]] = dict(score=q["score"], index=q["k"], geometry="shared elbow")
        if len(drawn) == 2 and legal(result["lines"], drawn, shape, g):
            return {**result, "pitchMeetings": dict(version=VERSION, drawn=drawn)}
    return None


def choose(options, existing, policy):
    uncertain = {
        q["id"]: max(q["score"], q["other"])
        for q in existing
        if max(q["score"], q["other"]) < policy.get(review_group(q), 0.0)
    }
    # Neighbouring template arms can encode the same mistaken subdivision.
    # An independently supported pair of returns is needed to add another.
    if (
        sum(
            max(q["score"], q["other"]) > 0.30
            and q["source"] not in TEMPLATES
            and q["id"] not in uncertain
            for q in existing
        )
        < 2
    ):
        return uncertain, None
    # The image supports both halves and an adjacent, differently
    # terminated proposal. Score the actual trace after clipping.
    rows = [
        q
        for q in options
        if q["diag"] > 0.9
        and q["gap"] < 1.65
        and q["score"] >= policy["add"]
        and q["support"] > 0.25
        and q["retained"] > 0.8
        and q["other"] > 0.25
        and q["confidence"] > 0.15
    ]
    return uncertain, max(rows, key=lambda q: q["score"], default=None)


def apply(graph, shape, g, p, options, existing, policy):
    review, choice = choose(options, existing, policy)
    result = graph
    drawn = {}
    if choice is not None and not review:
        pair = paired_arm(graph, shape, g, choice, options, policy)
        if pair is not None:
            return pair
        k = choice["k"]
        trial = parent.place(graph, shape, g, p[k], choice["score"])
        if trial is not None:
            q = trial["lines"][-1]
            if np.max(np.abs(np.array(q["points"]) * g - choice["line"])) < 0.001:
                q = {**q, "source": "meeting pitches", "score": round(choice["score"], 5)}
                result = {**trial, "lines": [*trial["lines"][:-1], q]}
                drawn[q["id"]] = dict(score=q["score"], index=k)
    if not review and not drawn:
        return graph
    if review:
        # A weak *role* is not permission to tear apart two incident faces.
        # Preserve the original coordinates in the unclassified review layer.
        seams = [
            {
                **q,
                "kind": "unclassified",
                "possibleKind": "valley",
                "reviewOnly": True,
                "reviewReason": "The inferred valley lacks an independent pitch intersection.",
            }
            for q in result["lines"]
            if q["id"] in review
        ]
        audit = result.get("faceAudit", {})
        result = {
            **result,
            "lines": [q for q in result["lines"] if q["id"] not in review],
            "visibleSeams": [*result.get("visibleSeams", []), *seams],
            "faceAudit": {
                **audit,
                "uncertainBoundaries": audit.get("uncertainBoundaries", 0) + len(seams),
            },
        }
    return {**result, "pitchMeetings": dict(version=VERSION, review=review, drawn=drawn)}


def revise(graph, photo, shape, g, *, inspect=None):
    if not eligible(graph, shape, g):
        return graph
    card, w = weights()
    p, options, existing = evidence(photo, shape, g, graph, w)
    if inspect is not None:
        inspect.update(
            paths=p[: len(p) - len(existing)].tolist(), options=[v["line"] for v in options]
        )
    extra = crossed_returns(graph, shape, g, existing, options, card["policy"])
    if extra:
        arm, guide = extra
        if inspect is not None:
            inspect["paths"].extend(arm.tolist())
        proposal = add_cross(graph, shape, g, arm, guide)
        if proposal is not None:
            if inspect is not None:
                inspect["options"].extend(arm.tolist())
            return proposal
    result = apply(graph, shape, g, p, options, existing, card["policy"])
    if result is not graph:
        return result
    fit = hip_fit(graph, photo, shape, g)
    if fit is graph:
        fit = seam(graph, photo, g, shape)
    if fit is graph:
        return graph
    changed = [q["id"] for q in fit["lines"] if q not in graph["lines"]]
    return {**fit, "pitchMeetings": dict(version=VERSION, fitted=changed)}


def drawing(graph, photo, roof, g):
    before = parent.drawing(graph, photo, roof, g)
    return revise(before, photo, base.first.active(roof, before), g)


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    trial = include_wing_spans == "pitch-meetings"
    before = parent.for_scene(
        root,
        scene,
        photo,
        roof,
        g,
        graph,
        include_wing_spans="valley-release" if trial else include_wing_spans,
        **options,
    )
    if not trial or options.get("lock_eave"):
        return before
    return revise(before, photo, base.first.active(roof, before), g)
