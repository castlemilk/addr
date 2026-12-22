"""Route an observed gable into one host plane or into a through ridge."""

import json
from functools import cache
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize

from . import roof_layer_evidence as core
from . import roof_side_pitches as parent
from .intersecting_pitch_evidence import units

MODEL = parent.MODEL.with_name("layered-pitches-v1")
norm = np.linalg.norm
digest = parent.digest


@cache
def weights():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    path = MODEL.with_suffix(".npz")
    if (
        card["version"] != MODEL.name
        or digest(path) != card["sha256"]
        or card["parent"] != digest(parent.MODEL.with_suffix(".json"))
        or card["features"] != digest(Path(core.__file__))
        or card["inference"] != digest(Path(__file__))
    ):
        raise ValueError("Stale or unregistered layered pitch weights")
    with np.load(path, allow_pickle=False) as arrays:
        return card, dict(arrays)


def estimate(x, y, w, mode):
    key = mode + "_"
    features = x if mode == "native" else np.column_stack([x, y])
    return parent.base.planes.parent.parent.parent.probability(
        features, {k[len(key) :]: v for k, v in w.items() if k.startswith(key)}
    )


def observe(b, photo, shape, g):
    if (
        b.get("layeredPitches")
        or b.get("sidePitches")
        or b.get("pitchReturns")
        or any(v.get("faces") or not v.get("reviewOnly") for v in b.get("visibleSeams", []))
        or b.get("roofAttachments")
        or any(len(v["points"]) != 2 for v in b["lines"])
    ):
        return
    return parent.observe(b, photo, shape, g)


def snap(ctx, wing, option, g, b):
    """Split a supported primary crest at a real junction, never at a nearby shadow."""
    tip = option[0]
    best = None
    for i, v in enumerate(b["lines"]):
        if v["kind"] != "ridge":
            continue
        a, z = np.asarray(v["points"]) * g
        u = units(z - a)
        if abs(u @ wing.lateral) < 0.97:
            continue
        # Intersect the crest and the projected wing axis.
        cut = a + u * ((tip - a) @ wing.lateral) / (u @ wing.lateral)
        if min((cut - a) @ u, (z - cut) @ u) < 0.82:
            continue
        gap = norm(cut - tip)
        if gap < 0.56 and (not best or gap < best[0]):
            best = (gap, i, cut)
    if best:
        return best[1], best[2]
    return None, tip


def contact(ctx, wing, option):
    # Project each possible step only to its own side of the extension.
    k = wing.edge
    r = ctx.ring
    feet = []
    for at, step in [(k, -1), ((k + 1) % len(r), 1)]:
        p = r[at]
        v = r[(at + step) % len(r)] - p
        z = float(wing.inset / (v @ wing.inward))
        feet.append(p + v * min(z, 1) if z < 0.94 else p + v)
    feet = np.array(feet)
    stop = option[1:].copy()
    # Only close tiny digitisation gaps here. Long returns are explicit.
    gap = norm(stop - feet, axis=1)
    stop[gap < 0.25] = feet[gap < 0.25]
    return feet, stop


def cells_for(ctx, folds, steps):
    """Node the boundary at each contact. Refuse interior crossing folds,
    dangling rays and repairs that would leave any face open."""
    rim = LineString(np.vstack([ctx.ring, ctx.ring[0]]))
    points = list(ctx.ring)
    edges = []
    for path in [v[1] for v in folds] + steps:
        pts = []
        for q in path:
            point = Point(q)
            if rim.distance(point) < 0.025:
                q = np.array(rim.interpolate(rim.project(point)).coords[0])
                if not any(norm(q - a) < 1e-6 for a in points):
                    points.append(q)
                else:
                    q = min(points, key=lambda a: norm(q - a))
            pts.append(q)
        path[:] = pts
        edges.append(LineString(path))
    points.sort(key=lambda p: rim.project(Point(p)))
    ring = [LineString([a, b]) for a, b in zip(points, points[1:] + points[:1], strict=True)]
    polys = list(polygonize(ring + edges))
    if not polys or any(p.interiors or not p.is_valid for p in polys):
        return
    if any(sum(p.boundary.buffer(1e-6).covers(edge) for p in polys) != 2 for edge in edges):
        return
    return [np.array(p.exterior.coords[:-1]) for p in polys]


def build(b, ctx, shape, g, wing, option, probability):
    joint, tip = snap(ctx, wing, option, g, b)
    feet, ends = contact(ctx, wing, option)
    raised = norm(feet - ends, axis=1) > 0.02
    arms = [LineString([tip, pt]) for pt in ends]
    cap = LineString([tip, wing.front])
    if cap.length < 1.4 or min(v.length for v in arms) < 1.2:
        return
    wings = Polygon(
        [
            tip,
            ends[0],
            feet[0],
            ctx.ring[wing.edge],
            ctx.ring[(wing.edge + 1) % len(ctx.ring)],
            feet[1],
            ends[1],
        ]
    )
    if not wings.is_valid:
        return
    folds = []
    removed = []
    for i, line in enumerate(b["lines"]):
        p = np.array(line["points"]) * g
        axis = LineString(p)
        score = line.get("score", 0.5)
        if i == joint:
            folds.extend([("ridge", [p[0], tip], score), ("ridge", [tip, p[1]], score)])
            continue
        # Only replace lines describing this wing, never an adjoining roof.
        targets = arms if line["kind"] == "valley" else [cap] if line["kind"] == "ridge" else []
        related = any(
            axis.intersection(v.buffer(0.70)).length > 0.73 * axis.length
            and abs(units(p[1] - p[0]) @ units(np.diff(np.array(v.coords), axis=0)[0])) > 0.94
            for v in targets
        )
        if related:
            removed.append(line["id"])
            continue
        if axis.intersects(wings.buffer(-0.06)):
            return
        folds.append((line["kind"], list(p), score))
    folds.extend([("valley", [tip, stop], probability) for stop in ends])
    folds.append(("ridge", [tip, wing.front], probability))
    steps = [[ends[j], feet[j]] for j in np.flatnonzero(raised)]
    cells = cells_for(ctx, folds, steps)
    if not cells:
        return
    tops = [(tip, probability)]
    for a in b.get("apexes", []):
        pt = np.array(a["point"]) * g
        if not wings.buffer(0.3).covers(Point(pt)) and norm(pt - tip) > 0.4:
            tops.append((pt, a.get("score", 0.5)))
    method = "one-sided ridge junction" if joint is not None else "gable on a roof face"
    h = parent.parent.joint.layouts.rebuild(b, shape, g, cells, folds, tops, method)
    if not h or any(len(v.get("faces", [])) != 2 for v in h["lines"]):
        return
    returns = []
    for i in np.flatnonzero(raised):
        span = LineString([ends[i] / g, feet[i] / g])
        faces = [
            f["id"]
            for f in h["roofFaces"]
            if Polygon(f["ring"], f["holes"]).boundary.buffer(0.00001).covers(span)
        ]
        # The original lower plane may wrap around the whole pair.
        source = h["lines"][int(i) - 3]
        if len(faces) != 2 or set(faces) != set(source["faces"]):
            return
        returns.append(
            dict(
                kind="possible step",
                points=list(map(list, span.coords)),
                faces=faces,
                fromValley=source["id"],
                reviewOnly=True,
            )
        )
    if returns:
        h["pitchReturns"] = returns
    if b.get("visibleSeams"):
        h["visibleSeams"] = list(b["visibleSeams"])
    if returns or h.get("visibleSeams"):
        h["faceAudit"].update(
            status="needs review", uncertainBoundaries=len(returns) + len(h.get("visibleSeams", []))
        )
    h["layeredPitches"] = dict(
        version=MODEL.name,
        method=method,
        sharedPoint=(tip / g).tolist(),
        faces=len(cells),
        replaced=removed,
        score=probability,
    )
    return h


def rank(ctx, wing, q, x, y, tree, mode):
    # Common evidence gets one vote irrespective of how many layers light up.
    p = estimate(x, y, tree, mode)
    lo, hi, stem, through, opposite = x[:, 14], x[:, 33], x[:, 52], x[:, 71], x[:, 109]
    one_side = hi + lo * 0.6 - 0.6 * opposite
    # A strong response directly across the apex suggests a second wing.
    # Leave crossing gables under the previous solver.
    merit = 0.50 * p + 0.27 * one_side + 0.19 * stem + 0.10 * through
    # If no primary ridge crosses the wing, favour the observed end of
    # the centreline over extending it to the far side of a dark patch.
    reach = (ctx.segments - wing.front) @ wing.inward
    side = (ctx.segments - wing.front) @ wing.lateral
    crest = (
        (abs(side).mean(1) < 0.32)
        & (reach.min(1) < wing.inset + 0.7)
        & (np.ptp(reach, axis=1) > 2.0)
    )
    if crest.any():
        end = reach[crest].max(1)
        proximity = np.exp(-np.square((x[:, 0, None] - end) / 0.3)).max(1)
        merit += 0.14 * proximity * (through < 0.3)
    if mode == "detail":
        merit += 0.07 * y[:, 10] + 0.04 * y[:, 27]
    keep = (p >= 0.025) & (stem >= 0.24) & (hi >= 0.31) & (opposite < 0.42)
    ids = np.flatnonzero(keep)
    return [
        (int(i), float(merit[i]), float(p[i]))
        for i in ids[np.argsort(-merit[ids], kind="stable")[:6]]
    ]


def hypotheses(b, ctx, shape, g, tree, mode, options):
    candidates = []
    for wing, q, x, y in options or []:
        for i, value, p in rank(ctx, wing, q, x, y, tree, mode):
            # When only one seam is seen, require a continuous observed
            # cap and a former fold at the same shoulder.
            explanation = dict(
                prob=p,
                quality=value,
                weak=float(x[i, 14]),
                strong=float(x[i, 33]),
                stem=float(x[i, 52]),
                across=float(x[i, 71]),
                opposite=float(x[i, 109]),
                stroke=float(y[i, 10]),
                flank=float(y[i, 27]),
                edge=int(wing.edge),
            )
            candidates.append((value, wing, q[i], explanation))
    for value, wing, option, info in sorted(candidates, key=lambda z: -z[0]):
        if value < 0.25:
            break
        trial = build(b, ctx, shape, g, wing, option, info["prob"])
        if trial is None:
            continue
        detail = trial["layeredPitches"]
        info["split"] = detail["method"] == "one-sided ridge junction"
        info["paired"] = bool(detail["replaced"])
        detail.update(evidence=info, layers=mode)
        yield info, trial


def route(info):
    if info["split"] and info["across"] > 0.48 and info["stem"] > 0.42 and info["opposite"] < 0.18:
        return "junction"
    if info["paired"] and info["stem"] > 0.68 and info["strong"] > 0.47 and info["opposite"] < 0.18:
        return "repair"
    if info["weak"] < 0.12 or info["stem"] < 0.36:
        return None
    return "face"


def watch(b, photo, shape, g, ctx):
    """Unresolved roofs are eligible only for a review of speculative lines."""
    from .intersecting_pitch_valleys import allowed
    from .wing_valley_spans import protected

    if (
        b.get("sidePitches")
        or b.get("layeredPitches")
        or b.get("jointPitches")
        or b.get("canopyEave")
        or b.get("shadowPlanes")
        or b.get("pitchReturns")
        or b.get("roofAttachments")
        or not allowed(b, shape, g)
    ):
        return
    labels = [
        *b.get("roofFaces", []),
        *b.get("apexes", []),
        *b.get("lines", []),
        *b.get("visibleSeams", []),
        b.get("eaveKeypoints") or {},
    ]
    if any(
        protected(v) or v.get("humanEdited") or v.get("checked") or v.get("source") == "manual"
        for v in labels
    ):
        return
    lines = [
        q
        for q in parent.previous(b)
        if q.get("source") == "pitched layout for review" and len(q["points"]) == 2
    ]
    family = b.get("roofForm", {}).get("family")
    if not lines or family not in ("pitched", "mixed", "unresolved"):
        return
    if ctx is None:
        fit = b.get("planeIntersections", {}).get("alignment")
        ctx = core.geo.image.context(
            photo, shape, g, np.array(fit["offset"] if fit else [0.0, 0.0]), family == "mixed"
        )
    if ctx is not None:
        eligible = [v for v in lines if not through_junction(v, b["lines"], g)]
        if eligible:
            return ctx, eligible


def through_junction(v, lines, g):
    """Keep an eave diagonal that continues into a hip across a crest.

    Very short links can be two estimates of the same apex. Only traverse a
    link present in the graph. A neighbouring roof or nearby line is no link.
    """
    edges = [
        (q["kind"], np.asarray(q["points"]) * g)
        for q in lines
        if len(q["points"]) == 2 and q["id"] != v["id"]
    ]

    def incident(pt):
        for kind, p in edges:
            dist = norm(p - pt, axis=1)
            i = int(dist.argmin())
            if dist[i] < 0.015:
                yield kind, p[1 - i], float(norm(p[1] - p[0]))

    path = np.array(v["points"]) * g
    for start, tip in [path, path[::-1]]:
        if norm(tip - start) < 1.2:
            continue
        u = units(tip - start)
        nodes = [tip] + [
            q for k, q, length in incident(tip) if k in ("hip", "ridge") and length <= 0.40
        ]
        for node in nodes:
            spokes = list(incident(node))
            ridge = any(
                k == "ridge" and length >= 1.5 and abs(units(q - node) @ u) < 0.92
                for k, q, length in spokes
            )
            opposite = any(
                k == "hip" and length >= 1.2 and units(q - node) @ u >= 0.95
                for k, q, length in spokes
            )
            if ridge and opposite:
                return True
    return False


def inspect_lines(active, stroke_tree):
    if not active:
        return []
    ctx, lines = active
    p = parent.core.canonical(np.array([v["points"] for v in lines]) * ctx.g)
    x = parent.core.profile(ctx, p)
    if x is None:
        return []
    stroke = core.sample(ctx, core.layers(ctx), p[:, 0], p[:, 1])
    prob = parent.base.planes.parent.parent.parent.probability
    optical = prob(np.column_stack([x[:, :20], stroke]), stroke_tree)
    traditional = prob(x, parent.weights()[1])
    response = core.geo.support(ctx, p[:, 0], p[:, 1])[:, 0]
    return [
        dict(id=v["id"], normal=float(a), stroke=float(h), support=float(s))
        for v, a, h, s in zip(lines, traditional, optical, response, strict=True)
    ]


def refer(b, checks, policy, mode):
    if mode == "native":
        return b
    weak = {
        v["id"]: v
        for v in checks
        if v["support"] < policy["direct"]
        and v["normal"] < policy["normal"]
        and v["stroke"] < policy["optical"]
    }
    if not weak:
        return b
    seams = [*b.get("visibleSeams", [])]
    keep = []
    for v in b["lines"]:
        if v["id"] not in weak:
            keep.append(v)
        else:
            seams.append(
                {
                    **v,
                    "kind": "unclassified",
                    "possibleKind": "valley",
                    "reviewOnly": True,
                    "reviewReason": "Check whether the template crease is a shadow, a roof step or a valley.",
                }
            )
    return {
        **b,
        "lines": keep,
        "visibleSeams": seams,
        "layeredPitches": dict(
            version=MODEL.name, method="template review", review=weak, layers=mode
        ),
        "faceAudit": {
            **b.get("faceAudit", {}),
            "status": "needs review",
            "uncertainBoundaries": len(seams),
        },
    }


def apply(b, photo, shape, g, mode="detail"):
    if b.get("layeredPitches"):
        return b
    ctx = observe(b, photo, shape, g)
    options = core.bank(ctx)
    active = watch(b, photo, shape, g, ctx)
    if options is None and not active:
        return b
    card, tree = weights()
    policy = card["policy"]
    for info, h in hypotheses(b, ctx, shape, g, tree, mode, options):
        key = route(info)
        if key and info["quality"] >= policy[key]:
            return h
    if not active or mode == "native":
        return b
    return refer(b, inspect_lines(active, stroke_weights()), policy, mode)


@cache
def stroke_weights():
    path = MODEL.with_name("pitch-strokes-v1.npz")
    if digest(path) != weights()[0]["stroke"]:
        raise ValueError("Stale stroke model")
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    trial = include_wing_spans == "layered-pitches"
    earlier = parent.for_scene(
        root,
        scene,
        photo,
        roof,
        g,
        graph,
        include_wing_spans="side-pitches" if trial else include_wing_spans,
        **options,
    )
    if not trial or options.get("lock_eave"):
        return earlier
    return apply(earlier, photo, parent.base.planes.base.first.active(roof, earlier), g)
