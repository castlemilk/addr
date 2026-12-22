"""Find interior valley junctions from observed plane edges, with or without an eave notch."""

import json
from functools import cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point

from . import roof_branch_candidates as core
from . import roof_shadow_planes as parent
from .intersecting_pitch_evidence import units

VERSION = "branch-planes-v1"
MODEL = parent.MODEL.with_name(VERSION)
planes = parent.planes
norm = np.linalg.norm


@cache
def load_trees():
    with np.load(MODEL.with_suffix(".npz"), allow_pickle=False) as w:
        return {k: {key[2:]: w[key] for key in w if key.startswith(k + "_")} for k in ("p", "s")}


@cache
def weights():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    if (
        card["version"] != VERSION
        or sha256(DECISIONS.read_bytes()).hexdigest() != card["decisions"]
        or card["parent"] != parent.weights()[0]["sha256"]
        or sha256(MODEL.with_suffix(".npz").read_bytes()).hexdigest() != card["sha256"]
        or sha256(Path(core.__file__).read_bytes()).hexdigest() != card["train"]["code"]
    ):
        raise ValueError("Unregistered branch detector")
    return card, load_trees()


def eligible(graph, shape, g):
    return (
        not graph.get("branchPlanes")
        and not graph.get("canopyEave")
        and graph.get("roofForm", {}).get("family") in ("pitched", "mixed")
        and parent.eligible(graph, shape, g)
    )


def observe(graph, photo, shape, g):
    if not eligible(graph, shape, g):
        return
    fit = graph.get("planeIntersections", {}).get("alignment")
    offset = np.array(fit["offset"] if fit else [0.0, 0.0])
    return core.context(photo, shape, g, offset, graph["roofForm"]["family"] == "mixed")


def propose(graph, photo, shape, g, w):
    ctx = observe(graph, photo, shape, g)
    if ctx is None:
        return
    p, s = core.candidates(ctx)
    if not len(s):
        return
    prob = planes.parent.parent.parent.probability
    previous = planes.base.previous(graph)
    raw = np.array([[a["points"][0], a["points"][-1]] for a in previous]).reshape(-1, 2, 2) * g
    back = raw[:, 1, 0] + 0.33 * raw[:, 1, 1] > raw[:, 0, 0] + 0.33 * raw[:, 0, 1]
    raw[back] = raw[back][:, ::-1]
    xs = core.branch_features(ctx, np.concatenate([s, raw]))
    if xs is None:
        return
    single = prob(xs, w["s"])
    pair = prob(core.pair_features(ctx, p), w["p"]) if len(p) else np.array([])

    def top(items, scores, n):
        return [
            [float(scores[i]), items[i].tolist()] for i in np.argsort(-scores, kind="stable")[:n]
        ]

    return dict(
        p=top(p, pair, 15),
        s=top(s, single[: len(s)], 35),
        earlier={v["id"]: float(sc) for sc, v in zip(single[len(s) :], previous, strict=True)},
    )


def shift_tip(b, roof, g, q):
    """Realign the shared tip of two existing valleys. Keep both outlet vertices."""
    existing = planes.base.previous(b)
    if len(existing) < 2 or not q["p"]:
        return
    old = np.asarray([segment_line["points"] for segment_line in existing]) * g
    for value, points in q["p"]:
        p = np.asarray(points)
        tip = p[0]
        outlets = p[1:]
        dist = norm(old - tip, axis=2)
        near = dist.argmin(1)
        nodes = old[np.arange(len(old)), near]
        ends = old[np.arange(len(old)), 1 - near]
        # The two optical arms must point to two different outlets.
        gaps = norm(outlets[:, None] - ends, axis=2)
        best = gaps.argmin(1)
        i, j = best
        if i == j or gaps.min(1).max() > 1.10 or norm(nodes[i] - nodes[j]) > 0.012:
            continue
        if any(roof.exterior.distance(Point(z / g)) * g > 0.18 for z in ends[best]):
            continue
        start = nodes[i]
        if not 0.16 <= norm(tip - start) <= 1.04:
            continue
        if any(
            LineString(v["points"]).distance(Point(start / g)) * g < 0.03
            for v in b["lines"]
            if v["kind"] != "valley"
        ):
            continue
        fixed = ends[best]
        axis = units(outlets - tip)
        before = (axis * units(fixed - start)).sum(1)
        after = (axis * units(fixed - tip)).sum(1)
        if after.min() < 0.985 or after.mean() <= before.mean() or after.min() <= before.min():
            continue
        h = planes.move_meeting(b, roof, g, start, tip)
        if h:
            return h, value, float(after.mean() - before.mean())


def dock(b, roof, g, path):
    """Trim a short overrun at an existing ridge or hip. Preserve the original axis."""
    s = LineString(path)
    pts = np.array(path, copy=True)
    clipped = False
    for v in b["lines"]:
        if v["kind"] not in ("hip", "ridge", "valley"):
            continue
        hit = s.intersection(LineString(np.array(v["points"]) * g))
        if hit.is_empty:
            continue
        if hit.geom_type != "Point":
            return
        distance = s.project(hit)
        gap = min(distance, s.length - distance)
        if gap > min(0.88, s.length * 0.29):
            return
        index = int(distance > s.length / 2)
        if gap < 1e-6:
            continue
        p = s.interpolate(distance + (-1 if index else 1) * 0.0001)
        if norm(pts[index] - path[index]) < gap:
            pts[index] = p.coords[0]
        clipped = True
    if not clipped or norm(pts[0] - pts[1]) < 1.4:
        return
    return pts


def actions(b, roof, g, q):
    """Candidate edits on a frozen graph. Each must pass the face and collision checks."""
    if not q:
        return
    # A supported arm can complete the opposite arm of an existing V.
    for score, p in q["p"][:6]:
        if score < 0.005:
            break
        fitted = np.array(p)
        for side in [1, 2]:
            segment_line, a = planes.find_arm(b, g, fitted[0], fitted[side])
            if not segment_line or norm(a - fitted[0]) > 0.57:
                continue
            h = planes.add_arm(b, roof, g, np.array([a, fitted[3 - side]]), score)
            if h:
                yield "sibling", score, h
    for score, p in q["s"][:8]:
        if score < 0.52:
            break
        segment = np.array(p)
        path = dock(b, roof, g, segment)
        if path is not None:
            h = planes.add_arm(b, roof, g, path, score)
            if h:
                yield "dock", score, h
        elif score >= 0.62:
            h = planes.add_arm(b, roof, g, segment, score)
            if h:
                yield "add", score, h


def choices(b, roof, g, q):
    """Only one hypothesis per very similar segment goes to the final decision."""
    if not q:
        return []
    out = [("existing", q["earlier"][v["id"]], v, b) for v in planes.base.previous(b)]
    for mode, score, h in actions(b, roof, g, q):
        if mode == "move":
            continue
        line = h["lines"][-1]
        x = np.asarray(line["points"]) * g

        def nearby(prev, x=x):
            y = np.asarray(prev[2]["points"]) * g
            return min(norm(x - y, axis=1).max(), norm(x - y[::-1], axis=1).max()) < 0.38

        if not any(nearby(r) for r in out):
            out.append((mode, score, line, h))
    return out


def describe(b, shape, g, options, ctx, q):
    """Score optical fit jointly with the pre-existing network. No survey inputs."""
    first = np.asarray([o[2]["points"] for o in options]) * g
    switch = first[:, 1, 0] + 0.33 * first[:, 1, 1] > first[:, 0, 0] + 0.33 * first[:, 0, 1]
    first[switch] = first[switch][:, ::-1]
    x = core.branch_features(ctx, first)
    if x is None:
        return
    rays = np.asarray([p for _, p in q["s"]])
    scores = np.asarray([v for v, _ in q["s"]])
    props = []
    for (kind, confidence, line, _), p in zip(options, first, strict=True):
        other = [v for v in b["lines"] if len(v["points"]) == 2 and v["id"] != line["id"]]
        ends = np.asarray([v["points"] for v in other]).reshape(-1, 2, 2) * g
        dist = norm(p[:, None, None] - ends[None], axis=3).min(2)
        nearby = dist.min(1, initial=12)
        contacts = np.array(
            [min((LineString(seg).distance(Point(z)) for seg in ends), default=12.0) for z in p]
        )
        same = norm(rays - p, axis=2).max(1)
        reverse = norm(rays - p[::-1], axis=2).max(1)
        error = np.minimum(same, reverse)
        votes = scores * np.exp(-error / 0.72)
        lengths = norm(ends[:, 1] - ends[:, 0], axis=1)
        spans = units(ends[:, 1] - ends[:, 0])
        d = units(p[1] - p[0])
        fraction = np.clip((ends - p[0]) @ d, 0, norm(p[1] - p[0]))
        along = np.abs(fraction[:, 1] - fraction[:, 0]) / np.maximum(
            0.01, np.minimum(lengths, norm(p[1] - p[0]))
        )
        lateral = abs((ends - p[0]) @ np.array([-d[1], d[0]])).mean(1)
        overlaps = along * abs(spans @ d) ** 18 * np.exp(-lateral / 0.78)
        props.append(
            [
                confidence,
                kind == "existing",
                kind == "sibling",
                kind == "dock",
                len(other),
                sum(segment_line["kind"] == "valley" for segment_line in other),
                nearby.min(),
                nearby.max(),
                contacts.min(),
                contacts.max(),
                (dist < 0.28).sum(),
                votes.max(),
                votes.sum(),
                (error < 0.82).sum(),
                overlaps.max(initial=0),
                shape.area * g * g,
                shape.length * g,
                ctx.mixed,
            ]
        )
    return np.column_stack([props, x]).astype("f4")


DECISIONS = MODEL.with_name("branch-decisions-v1.npz")


@cache
def decision_weights():
    with np.load(DECISIONS, allow_pickle=False) as w:
        return {
            k: {key[len(k) + 1 :]: w[key] for key in w if key.startswith(k + "_")}
            for k in ("match", "keep")
        }


def select(x, match, keep, policy):
    """Pick at most one new arm on the frozen graph, or refer uncertain roles."""
    incumbent = x[:, 1] > 0
    sibling = x[:, 2] > 0
    clipped = x[:, 3] > 0
    # Columns 18 onward are the native line descriptors in branch_features.
    v = x[:, 0]
    axis = x[:, 19]
    eave = x[:, 25]
    corner = x[:, 26]
    cohere = x[:, 20]
    crossing = clipped & (v >= policy["corner"]) & (corner < 0.25) & (eave < 0.09) & (axis <= 0.85)
    other = sibling & (keep >= policy["sibling"]) & (match >= 0.30) & (axis <= 0.90)
    attached = (
        (x[:, 8] < 0.35)
        & (cohere >= 0.7)
        & (match >= policy["attached"])
        & (keep >= 0.65)
        & ((v >= 0.73) | (clipped & (eave < 0.25)))
        & (axis < 0.93)
    )
    approved = ~incumbent & (crossing | other | attached)
    if approved.any():
        rank = match + 0.6 * keep + 0.15 * v + 0.6 * crossing
        return int(np.argmax(np.where(approved, rank, -1))), []
    weak = incumbent & (keep < policy["weakKeep"]) & (match < policy["weakMatch"])
    return None, np.flatnonzero(weak).tolist()


def gable(b, roof, g, q, ctx):
    """A photographed V can meet the side of a long gable. Require both
    arms and independent crest evidence either side of the intersection."""
    if (
        len(b["lines"]) != 1
        or b["lines"][0]["kind"] != "ridge"
        or len(b["lines"][0]["points"]) != 2
        or len(b.get("roofFaces", [])) != 2
        or b.get("visibleSeams")
        or len(ctx.ring) < 6
        or b["roofForm"]["family"] != "pitched"
    ):
        return
    line = b["lines"][0]
    crest = np.array(line["points"]) * g
    axis = units(crest[1] - crest[0])
    seg = ctx.segments
    u = units(seg[:, 1] - seg[:, 0])
    parallel = abs(u @ axis) > 0.99
    for score, ps in q["p"][:6]:
        if score < 0.035:
            break
        p = np.array(ps)
        tip = p[0]
        if not 0.05 < LineString(crest).distance(Point(tip)) < 0.74:
            continue
        vec = p[1:] - tip
        sides = units(vec)
        sizes = norm(vec, axis=1)
        if (
            abs(sides[0] @ sides[1]) > 0.22
            or min(sizes) < 0.7 * max(sizes)
            or abs(units(sides.sum(0)) @ axis) > 0.22
            or sizes.min() < 1.95
        ):
            continue
        # Confirm both pitched seams and the two halves of the long crest.
        rel = seg - tip
        aligned = norm(rel, axis=2).min(1) < 0.68
        if not all(
            (((u @ v) ** 2 > 0.97) & aligned & (np.max(rel @ v, axis=1) > 0.63 * r)).any()
            for v, r in zip(sides, sizes, strict=True)
        ):
            continue
        match = parallel & aligned
        if not ((rel[match] @ axis > 1.45).any() and (rel[match] @ axis < -1.45).any()):
            continue
        main = units(
            np.mean(np.where(((u[match] @ axis) > 0)[:, None], u[match], -u[match]), axis=0)
        )
        yield score, p, main


def refit_crest(graph, shape, g, p, score, main):
    """Keep the crest straight and rebuild the two affected polygons from the eave."""
    from shapely.errors import GEOSException
    from shapely.geometry import Polygon
    from shapely.ops import split

    old = graph["lines"][0]
    original = np.array(old["points"]) * g
    if any(Polygon(h).area * g * g > 0.02 for h in shape.interiors):
        return
    if not all(shape.boundary.distance(Point(z / g)) * g < 0.03 for z in original):
        return
    span = shape.length * g
    ray = LineString((p[0] + np.array([-main, main]) * span) / g)
    try:
        cut = shape.intersection(ray)
        cells = list(split(shape, ray).geoms)
    except GEOSException:
        return
    if len(cells) != 2 or cut.geom_type != "LineString" or cut.is_empty:
        return
    ends = np.array([cut.coords[0], cut.coords[-1]]) * g
    if norm(ends - original, axis=1).max() > 0.98 or min(c.area for c in cells) < 0.2 * shape.area:
        return
    if (
        any(not c.is_valid for c in cells)
        or abs(sum(c.area for c in cells) - shape.area) * g * g > 0.001
    ):
        return
    faces = []
    old_faces = graph["roofFaces"]
    if not all(Polygon(f["ring"], f.get("holes", [])).is_valid for f in old_faces):
        return
    for f in old_faces:
        old_poly = Polygon(f["ring"], f.get("holes", []))
        z = max(cells, key=lambda a: a.intersection(old_poly).area)
        if z.intersection(old_poly).area < 0.80 * old_poly.area:
            return
        faces.append(
            dict(
                id=f["id"],
                ring=np.array(z.exterior.coords[:-1]).tolist(),
                holes=[np.array(h.coords[:-1]).tolist() for h in z.interiors],
                areaM2=round(z.area * g * g, 4),
            )
        )
    if Polygon(faces[0]["ring"]).equals(Polygon(faces[1]["ring"])):
        return
    nodes = []
    for a in graph.get("apexes", []):
        error = norm(original - np.array(a["point"]) * g, axis=1)
        if error.min() > 0.05:
            return
        nodes.append({**a, "point": (ends[error.argmin()] / g).tolist()})
    h = {
        **graph,
        "lines": [{**old, "points": (ends / g).tolist(), "source": "registered gable crest"}],
        "roofFaces": faces,
        "apexes": nodes,
    }
    # Keep the common tip 0.1 mm inside its face to prevent a floating-point crossing.
    d = units(p[1:].mean(0) - p[0])
    fitted = p.copy()
    fitted[0] += 0.0001 * d
    return planes.paired(h, shape, g, fitted, score, dict(move=1.1, one=1.1, both=0.0))


def record(b, h, mode, **details):
    added = len(planes.base.previous(h)) - len(planes.base.previous(b))
    return {
        **h,
        "branchPlanes": dict(
            version=VERSION, mode=mode, added=max(0, added), review=max(0, -added), **details
        ),
        "faceAudit": {
            **h.get("faceAudit", {}),
            "status": "needs review",
            "uncertainBoundaries": len(h.get("visibleSeams", [])),
            "openFolds": sum(bool(v.get("openInFace")) for v in h["lines"]),
        },
    }


def revise(b, photo, shape, g):
    if not eligible(b, shape, g):
        return b
    card, w = weights()
    q = propose(b, photo, shape, g, w)
    if not q:
        return b
    change = shift_tip(b, shape, g, q)
    if change:
        h, score, gain = change
        return record(b, h, "tip", score=score, alignmentGain=gain)
    ctx = observe(b, photo, shape, g)
    for score, p, main in gable(b, shape, g, q, ctx):
        h = refit_crest(b, shape, g, p, score, main)
        if h:
            return record(b, h, "gable", score=score)
    options = choices(b, shape, g, q)
    if not options:
        return b
    x = describe(b, shape, g, options, ctx, q)
    if x is None:
        return b
    votes = decision_weights()
    score, keep = (planes.parent.parent.parent.probability(x, votes[k]) for k in ("match", "keep"))
    i, review = select(x, score, keep, card["policy"])
    if i is not None:
        mode, v, _, h = options[i]
        return record(b, h, mode, score=v, support=float(keep[i]), match=float(score[i]))
    if not review:
        return b
    keys = {options[j][2]["id"] for j in review}
    seams = b.get("visibleSeams", []) + [
        {
            **v,
            "kind": "unclassified",
            "possibleKind": "valley",
            "reviewOnly": True,
            "reviewReason": "Low support for a valley along this seam. Check both planes.",
        }
        for v in b["lines"]
        if v["id"] in keys
    ]
    h = {**b, "lines": [v for v in b["lines"] if v["id"] not in keys], "visibleSeams": seams}
    return record(b, h, "review", uncertain=sorted(keys))


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    trial = include_wing_spans == "branch-planes"
    b = parent.for_scene(
        root,
        scene,
        photo,
        roof,
        g,
        graph,
        include_wing_spans="shadow-planes" if trial else include_wing_spans,
        **options,
    )
    if not trial or options.get("lock_eave"):
        return b
    return revise(b, photo, planes.base.first.active(roof, b), g)
