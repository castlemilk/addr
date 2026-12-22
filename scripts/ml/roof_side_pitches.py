"""Choose a local pitch fit without treating every extension as part of one big rectangle."""

import json
from functools import cache
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from . import roof_extension_evidence as core
from . import roof_gable_returns as parent
from .intersecting_pitch_evidence import cross, units

MODEL = parent.joint.MODEL.with_name("side-pitches-v1")
base = parent.joint.base
previous = base.planes.base.previous
norm = np.linalg.norm
digest = parent.joint.digest


@cache
def weights():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    file = MODEL.with_suffix(".npz")
    if (
        card["version"] != MODEL.name
        or card["sha256"] != digest(file)
        or card["parent"] != digest(parent.POLICY)
        or card["features"] != digest(Path(core.__file__))
        or card["inference"] != digest(Path(__file__))
    ):
        raise ValueError("Unregistered side-extension model")
    with np.load(file, allow_pickle=False) as f:
        return card, dict(f)


def score(ctx, paths, w):
    if not len(paths):
        return np.empty(0)
    x = core.profile(ctx, core.canonical(paths))
    if x is not None:
        return base.planes.parent.parent.parent.probability(x, w)


def adjust(ctx, fit):
    # Fit the two opposite slopes of a projecting gable independently.
    o = fit["centre"]
    v = units(fit["feet"] - fit["ends"])
    u = v[:, ::-1] * [1, -1]
    u *= np.sign((u * (fit["ends"] - o)).sum(1, keepdims=True))
    p = ctx.segments - o
    d = fit["ends"] - o
    w = (d * u).sum(1)
    h = (d * v).sum(1)
    ratio = h / w
    x = (p[None] * u[:, None, None]).sum(3)
    y = (p[None] * v[:, None, None]).sum(3)
    t = np.sum(x * y, axis=2) / np.maximum(np.sum(x * x, axis=2), 0.01)
    extent = np.ptp(x, axis=2)
    ok = (
        (np.minimum(x.max(2), w[:, None]) - np.maximum(0, x.min(2)) > w[:, None] * 0.32)
        & (x.min(2) > -0.60)
        & (abs(t - ratio[:, None]) < 0.21)
    )
    gap = abs(y - x * ratio[:, None, None]).mean(2)
    strong = ok & (gap < 0.32)
    wts = strong * extent / (1.0 + (gap / 0.23) ** 2)
    # anchor same-side pair on actual cap ends
    ix = wts.argmax(1)
    q = t[np.arange(len(ix)), ix]
    delta = q - ratio
    side = (v @ v.T) > 0.95
    if not strong.any(1).all():
        return fit
    ok = (abs(side @ delta) > 0.05) & (abs(2 * delta - side @ delta) < 0.15)
    delta = np.where(ok, side @ delta * 0.5, 0)
    ends = fit["ends"] + v * (delta * w)[:, None]
    return {**fit, "ends": ends}


def shared_span(ctx, fit, cap=0.25):
    """A matched pair of opposite, visible seams can correct a short
    width estimate. Don't extrapolate from one shadow or one isolated edge."""
    o = fit["centre"]
    seg = ctx.segments - o
    rays = units(fit["ends"] - o)
    length = norm(fit["ends"] - o, axis=1)
    x = seg @ rays.T
    hi = x.max(1).T
    lo = x.min(1).T
    lateral = abs(cross(seg[None], rays[:, None, None])).mean(2)
    cosine = abs(rays @ units(seg[:, 0] - seg[:, 1]).T)
    ratio = hi / length[:, None]
    visible = (
        (lo > -0.65)
        & (lo < 0.6 * length[:, None])
        & (ratio > 0.88)
        & (ratio < 1.25)
        & (lateral < 0.30)
        & (cosine > 0.98)
    )
    spans = np.array(
        [
            np.median(row[mask]) if mask.any() else 0
            for row, mask in zip(ratio, visible, strict=True)
        ]
    )
    paired = (spans[:2] > 1.04) & (spans[2:] > 1.04) & (abs(spans[:2] - spans[2:]) < 0.05)
    if not paired.any() or np.any((spans > 0) & (spans < 0.96)):
        return fit
    # Move the shared gable sides together, at most two 12.5 cm pixels.
    scale = 1 + min(cap / length.max(), np.min(spans[np.tile(paired, 2)]) - 1)
    ends = o + scale * (fit["ends"] - o)
    v = units(fit["feet"] - fit["ends"])
    distance = core.geom.image.to_edge(ctx, np.stack([ends, ends + v], axis=1))
    if not np.isfinite(distance).all() or min(distance) < 0.45:
        return fit
    return {**fit, "ends": ends, "feet": ends + v * distance[:, None]}


def adjacent(ctx, fit):
    """Prefer actual concave eaves over an inferred step around the outside."""
    o = fit["centre"]
    points, axes = core.notches(ctx)
    d = units(fit["ends"] - o)
    if len(points) != 4:
        return
    near = norm(points[:, None] - fit["ends"], axis=2)
    j = near.argmin(0)
    if len(set(j)) != 4 or near.min(0).max() > 1.05 or (axes[j] * d).sum(1).max() > -0.90:
        return
    return points[j]


def arms(fit):
    return np.stack([np.broadcast_to(fit["centre"], (4, 2)), fit["ends"]], axis=1)


def protected_branch(b, fit, g, ctx):
    """Preserve an independent branch outside the common crossing. A duplicate
    touching a full set of arms may be released only with no image support."""
    captures = [LineString(p).buffer(0.75) for p in arms(fit)]
    unmatched = []
    matched = set()
    for line in previous(b):
        p = np.asarray(line["points"]) * g
        path = LineString(p)
        fractions = [path.intersection(buf).length / max(1e-6, path.length) for buf in captures]
        if max(fractions) > 0.67:
            matched.add(int(np.argmax(fractions)))
        elif path.length > 1.0:
            unmatched.append(p)
    if not unmatched:
        return False
    if len(matched) != 4 or len(unmatched) > 1:
        return True
    p = unmatched[0]
    return bool(
        norm(p[:, None] - fit["ends"], axis=2).min() > 0.8
        or core.geom.support(ctx, p[:1], p[1:])[0, 0] > 0.04
    )


def oblique(ctx, fit):
    """One continuous diagonal and a crossing of two crests can explain
    a shadowed, unequal gable. Only a real inside corner can limit its sides."""
    notch, _ = core.notches(ctx)
    if len(notch) != 1:
        return
    o = fit["centre"]
    diagonal = fit["tips"][1::2] - o
    rays = units(diagonal)
    ridges = fit["tips"][::2]
    start = np.tile(o, (4, 1))
    local = np.median(norm(fit["ends"] - o, axis=1))
    supports = core.geom.support(
        ctx, start, o + units(ridges - o) * np.minimum(norm(ridges - o, axis=1), local)[:, None]
    )[:, 0]
    if sum(supports > 0.45) < 3 or fit["confidence"] < 0.2:
        return
    optical = core.geom.support(ctx, start, o + diagonal)
    strips = core.geom.strips(ctx, start, o + diagonal)
    far = int((optical[:, 0] * optical[:, 2]).argmax())
    other = (far + 2) % 4
    if optical[far, 2] < 0.50 or optical[far, 0] < 0.48 or min(strips[[far, other], 0]) < 28:
        return
    v = notch[0] - o
    if np.argmax(rays @ v) != other or units(v) @ rays[other] < 0.95:
        return
    # A visible run can reach the opposite outside edge. On the two
    # shorter sides the inside corner gives the limit in each direction.
    axes = ctx.axes[:2]
    coords = v @ axes.T
    if min(abs(coords)) < 1.4:
        return
    directions = units(coords[:, None] * axes)
    component = rays @ directions.T
    run = abs(coords) / np.maximum(0.001, component)
    cut = run.min(1)
    ends = o + cut[:, None] * rays
    ends[far] = o + diagonal[far]
    feet = ends.copy()
    for i in range(4):
        if i == far:
            continue
        if i == other:
            feet[i] = notch[0]
            continue
        if not 1.8 < cut[i] < norm(diagonal[i]) - 0.1:
            return
        step = directions[1 - int(run[i].argmin())].copy()
        if step @ rays[i] < 0:
            step *= -1
        ray = np.array([[ends[i], ends[i] + step]])
        gap = core.geom.image.to_edge(ctx, ray)[0]
        if not 0.2 < gap < 2.5 * cut[i]:
            return
        feet[i] += step * gap
    return {**fit, "ends": ends, "feet": feet, "direct": far}


def mixed_faces(b, ctx, shape, g, fit):
    # A step only exists between a real interior stop and its eave.
    o = fit["centre"]
    ends = fit["ends"]
    rim = fit["tips"].copy()
    rim[1::2] = fit["feet"]
    cells = parent.joint.partition(ctx.ring, o, rim)
    if not cells:
        return
    for i, ring in enumerate(cells):
        if i // 2 != fit["direct"]:
            cells[i] = np.insert(ring, 1 if i % 2 else len(ring), ends[i // 2], axis=0)
    confidence = fit["confidence"]
    folds = [("ridge", [o, q], confidence) for q in rim[::2]] + [
        ("valley", [o, q], confidence) for q in ends
    ]
    h = parent.joint.layouts.rebuild(
        b, shape, g, cells, folds, [(o, confidence)], "unequal gable returns"
    )
    if not h or any(len(q.get("faces", [])) != 2 for q in h["lines"]):
        return
    steps = []
    for i, foot in enumerate(fit["feet"]):
        if i == fit["direct"]:
            continue
        line = h["lines"][4 + i]
        span = LineString(np.stack([ends[i], foot]) / g)
        faces = [
            f["id"]
            for f in h["roofFaces"]
            if Polygon(f["ring"], f["holes"]).boundary.buffer(0.00001).covers(span)
        ]
        if set(faces) != set(line["faces"]):
            return
        steps.append(
            dict(
                kind="possible step",
                points=list(map(list, span.coords)),
                faces=faces,
                fromValley=line["id"],
                reviewOnly=True,
            )
        )
    return {
        **h,
        "pitchReturns": steps,
        "jointPitches": dict(
            version=MODEL.name,
            sharedPoint=(o / g).tolist(),
            faces=8,
            confidence=confidence,
            method="unequal gable returns",
        ),
    }


def anchor(ctx, graph, g, path):
    """Require a junction in the graph or a meeting of independent image lines."""
    tip, foot = path
    existing = (
        np.asarray([v["points"] for v in graph["lines"] if len(v["points"]) == 2]).reshape(-1, 2, 2)
        * g
    )
    distance = min((LineString(line).distance(Point(tip)) for line in existing), default=12.0)
    u = units(foot - tip)
    crease = ctx.segments
    d = units(crease[:, 1] - crease[:, 0])
    delta = norm(crease - tip, axis=2).min(1)
    length = norm(crease[:, 1] - crease[:, 0], axis=1)
    different = abs(d @ u) < 0.90
    branch = np.exp(-np.square(delta / 0.47)) * different * np.minimum(1, length / 2)
    alignment = abs(d @ u)
    lat = abs(cross(crease - tip, u)).mean(1)
    fit = np.exp(-lat / 0.22 - (1 - alignment) / 0.012)
    span = (crease - tip) @ u
    covers = np.minimum(span.max(1), norm(foot - tip)) - np.maximum(0, span.min(1))
    exact = fit * np.maximum(0, covers) / norm(foot - tip)
    return norm(foot - tip), distance, branch.max(), exact.max()


def meeting(b, ctx, shape, g, w):
    if len(ctx.ring) > 24 or any(len(v["points"]) != 2 for v in b["lines"]):
        return
    data = parent.geom.proposals(ctx)
    if data is None:
        return
    raw = parent.hypotheses(ctx, *data, parent.joint.weights()[1])
    if not raw:
        return
    near = adjacent(ctx, raw)
    if near is not None:
        fit = {**raw, "ends": near}
    else:
        initial = adjust(ctx, raw)
        fit = shared_span(ctx, initial)
        # A larger extension may break contact with a previous branch.
        # Back off one image pixel, then fall back to the optical fit.
        if fit is not initial and protected_branch(b, fit, g, ctx):
            fit = shared_span(ctx, initial, cap=min(g, 0.125))
            if protected_branch(b, fit, g, ctx):
                fit = initial
    o = fit["centre"]
    unequal = oblique(ctx, fit) if near is None and not previous(b) else None
    if unequal:
        fit = unequal
        h = mixed_faces(b, ctx, shape, g, fit)
    elif near is not None:
        tips = fit["tips"].copy()
        tips[1::2] = near
        # Existing branches are handled by the independent-branch check.
        h = parent.joint.construct(
            {**b, "lines": []},
            shape,
            g,
            ctx,
            o,
            tips,
            list(range(8)),
            fit["confidence"],
            fit["quality"],
        )
    else:
        h = parent.build(b, shape, g, ctx, fit)
    if not h:
        return
    p = score(ctx, arms(fit), w)
    if p is None:
        return
    radial = fit["tips"][::2]
    ridges = core.geom.support(ctx, np.tile(o, (4, 1)), radial)[:, 0]
    length = norm(radial - o, axis=1)
    body = norm(fit["ends"] - o, axis=1)
    # Compare the core of the junction, so a long annex cannot overwhelm the fit.
    inner = o + units(radial - o) * np.minimum(length, body.mean())[:, None]
    roots = core.geom.support(ctx, np.tile(o, (4, 1)), inner)[:, 0]
    return h, dict(
        quality=fit["quality"],
        p=p.tolist(),
        ridges=ridges.tolist(),
        inner=roots.tolist(),
        step=near is None,
        unequal=bool(unequal),
        independent=protected_branch(b, fit, g, ctx),
        confidence=fit["confidence"],
        wings=fit["creases"].tolist(),
        turns=fit["turns"].tolist(),
        refitted=bool(np.any(fit["ends"] != raw["ends"])),
    )


def observe(b, photo, shape, g):
    if (
        b.get("jointPitches")
        or b.get("sidePitches")
        or b.get("terraceSteps")
        or any(line.get("kind") not in ("ridge", "hip", "valley") for line in b.get("lines", []))
    ):
        return
    return base.observe({**b, "branchPlanes": None}, photo, shape, g)


def candidates(b, ctx, g, w):
    # Score all the existing lines in context. Keep other face boundaries untyped
    # if the drawing is better supported as a step than as a valley.
    lines = previous(b)
    existing = np.asarray([q["points"] for q in lines]).reshape(-1, 2, 2) * g
    p = core.notch_paths(ctx)
    paths = np.concatenate([existing, p])
    if not len(paths):
        return [], []
    probs = score(ctx, paths, w)
    if probs is None:
        return [], []
    a, c = paths.transpose(1, 0, 2)
    support = core.geom.support(ctx, a, c)
    weak = []
    for i, q in enumerate(lines):
        if q.get("source") == "pitched layout for review":
            weak.append((q, float(probs[i]), float(support[i, 0])))
    options = []
    for i in np.argsort(-probs[len(existing) :], kind="stable")[:12] + len(existing):
        if probs[i] < 0.38:
            break
        if support[i, 0] < 0.22:
            continue
        length, dist, branch, optical = anchor(ctx, b, g, paths[i])
        if dist > 2.5 and branch < 0.55:
            continue
        if 1.6 < length < 5.0 and optical >= 0.22:
            options.append((paths[i], float(probs[i]), float(support[i, 0])))
    return weak, options


def admit(info, existing):
    if info["independent"]:
        return False
    if existing:
        return info["refitted"]
    if info["unequal"]:
        return True  # Through-crease and three-ridge checks in oblique().
    p = np.asarray(info["p"])
    if not info["step"]:
        return p.min() > 0.5 and info["confidence"] > 0.55
    # Evidence must straddle the centre. A high probability for one pair
    # alone cannot supply the two hidden valleys on the back of a roof.
    ridge = np.array(info["inner"])
    return (
        np.max(ridge) > 0.78
        and np.sum(ridge > 0.50) >= 3
        and min(info["wings"]) > 0.35
        and info["quality"] > 1.05
        and p.mean() >= 0.32
        and p.min() > 0.10
        and info["confidence"] > 0.45
    )


def apply(b, h, ctx, shape, g, tree, policy):
    layout = meeting(b, ctx, shape, g, tree)
    if layout:
        proposal, info = layout
        if admit(info, h is not b):
            if proposal["lines"] == h["lines"]:
                return h
            method = (
                "unequal wings"
                if info["unequal"]
                else "eave corners"
                if not info["step"]
                else "raised gable"
            )
            proposal["jointPitches"]["replaces"] = [
                dict(id=v["id"], kind=v["kind"]) for v in b["lines"]
            ]
            return {**proposal, "sidePitches": dict(version=MODEL.name, mode=method, evidence=info)}
    if h is not b:
        return h
    weak, alternatives = candidates(b, ctx, g, tree)
    for path, p, support in alternatives:
        if p < policy["draw"] or support < policy["support"]:
            continue
        changed = base.planes.add_arm(b, shape, g, path, p)
        if changed:
            return {
                **changed,
                "sidePitches": dict(
                    version=MODEL.name, mode="eave to junction", score=p, support=support
                ),
                "faceAudit": {
                    **changed.get("faceAudit", {}),
                    "status": "needs review",
                    "openFolds": sum(bool(q.get("openInFace")) for q in changed["lines"]),
                },
            }
    # Keep the face boundary for inspection. A dark strip or tree on its
    # own is not evidence against a crease with strong geometric support.
    low = {q["id"]: p for q, p, s in weak if p < policy["refer"] and s < 0.04}
    if not low:
        return b
    seams = b.get("visibleSeams", []) + [
        {
            **v,
            "kind": "unclassified",
            "possibleKind": "valley",
            "reviewOnly": True,
            "reviewReason": "Check for a step or a shadow at the edge of the extension.",
        }
        for v in b["lines"]
        if v["id"] in low
    ]
    return {
        **b,
        "lines": [v for v in b["lines"] if v["id"] not in low],
        "visibleSeams": seams,
        "sidePitches": dict(version=MODEL.name, mode="uncertain valley", review=low),
        "faceAudit": {
            **b.get("faceAudit", {}),
            "status": "needs review",
            "uncertainBoundaries": len(seams),
        },
    }


def revise(b, photo, shape, g):
    if b.get("sidePitches"):
        return b
    h = parent.revise(b, photo, shape, g)
    ctx = observe(b, photo, shape, g)
    if ctx is None:
        return h
    card, w = weights()
    return apply(b, h, ctx, shape, g, w, card["policy"])


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    if include_wing_spans != "side-pitches":
        return parent.for_scene(
            root, scene, photo, roof, g, graph, include_wing_spans=include_wing_spans, **options
        )
    b = parent.joint.for_scene(
        root, scene, photo, roof, g, graph, include_wing_spans="joint-pitches", **options
    )
    if options.get("lock_eave"):
        return b
    return revise(b, photo, parent.joint.base.planes.base.first.active(roof, b), g)
