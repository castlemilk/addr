"""Short crosses where the four valleys finish on the two sides of a raised gable."""

import json
from functools import cache
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Polygon

from . import roof_joint_pitches as joint
from .intersecting_pitch_evidence import units

POLICY = joint.MODEL.with_name("gable-returns-v1.json")
geom = joint.geometry
norm = np.linalg.norm


def hypotheses(ctx, o, tips, x, tree):
    # Keep the same trained sector score, even on corners where the eave
    # is further from the crossing than the end of the intersection.
    p, score, _ = joint.rank(x, tree)
    spans = norm(tips[:, ::2] - o[:, None], axis=2)
    keep = (
        (p.mean(1) > 0.21)
        & (p.min(1) > 0.025)
        & (x[:, :, 0].mean(1) > 0.11)
        & (spans.max(1) < 2.35 * spans.min(1))
    )
    if not keep.any():
        return
    sel = np.flatnonzero(keep)[np.argsort(-score[keep], kind="stable")[:7]]
    # Vary the half-width of the raised gable and its orientation together.
    # Signs are shared across the whole junction. Returns cannot turn at will.
    ratios = np.arange(0.29, 0.91, 0.025)
    ids = np.repeat(sel, 2 * len(ratios))
    axis = np.tile(np.repeat([0, 1], len(ratios)), len(sel))
    distance = norm(tips[:, 1::2] - o[:, None], axis=2)
    run = np.median(distance[ids], axis=1) * np.tile(ratios, 2 * len(sel))
    diagonal = units(tips[ids, 1::2] - o[ids, None])
    ends = o[ids, None] + run[:, None, None] * diagonal
    u = ctx.axes[axis, None]
    normal = u * np.sign((diagonal * u).sum(2, keepdims=True))
    ray = np.stack([ends, ends + normal], axis=2).reshape(-1, 2, 2)
    length = geom.image.to_edge(ctx, ray).reshape(-1, 4)
    ok = (
        (run > 1.9)
        & (length.min(1) > 0.70)
        & (length.max(1) < run * 1.8)
        & (distance[ids].min(1) > run + 0.70)
    )
    if not ok.any():
        return
    feet = ends[ok] + normal[ok] * length[ok, :, None]
    ids = ids[ok]
    ends = ends[ok]
    a = np.repeat(o[ids], 4, axis=0)
    b = ends.reshape(-1, 2)
    c = feet.reshape(-1, 2)
    out = tips[ids, 1::2].reshape(-1, 2)

    def response(y, z):
        support = geom.support(ctx, y, z)[:, 0]
        shade = geom.strips(ctx, y, z)
        edge = np.maximum(shade[:, 3], shade[:, 8])
        return (0.68 * support + 0.32 * np.minimum(1.0, edge / 25)).reshape(-1, 4)

    bound = response(b, c)
    arm = response(a, b)
    runoff = response(b, out)
    # Direct support for the four steps and valley seams. A straight
    # continuation competes against each turn and discourages premature stops.
    quality = (
        0.30 * score[ids]
        + 0.80 * arm.mean(1)
        + 0.42 * arm.min(1)
        + 0.80 * bound.mean(1)
        + 0.32 * bound.min(1)
        - 0.44 * runoff.mean(1)
    )
    k = int(quality.argmax())
    i = ids[k]
    return dict(
        centre=o[i],
        tips=tips[i],
        ends=ends[k],
        feet=feet[k],
        quality=float(quality[k]),
        fit=float(score[i]),
        creases=arm[k],
        turns=bound[k],
        straight=runoff[k],
        confidence=float(p[i].mean()),
    )


def build(graph, shape, g, ctx, fit):
    # One continuous path from the summit to each eave. Each internal
    # stop has two incident edges and the return remains typed for review.
    # A group of sliver holes left by meshing may be smaller than a
    # single sample in total. Keep the input ring intact for mapping.
    missing = sum(Polygon(h).area for h in shape.interiors)
    if missing >= 1.0 or missing * g * g > 0.025:
        return
    shape = Polygon(shape.exterior)
    o = fit["centre"]
    ends = fit["ends"]
    feet = fit["feet"]
    boundary = fit["tips"].copy()
    boundary[1::2] = feet
    cells = joint.partition(ctx.ring, o, boundary)
    if cells is None:
        return
    for i, ring in enumerate(cells):
        j = i // 2
        # Sector i runs from ray i to ray i+1 in CCW order.
        cells[i] = np.insert(ring, 1 if i % 2 else len(ring), ends[j], axis=0)
    confidence = fit["confidence"]
    folds = [("ridge", [o, v], confidence) for v in boundary[::2]]
    folds.extend(("valley", [o, v], confidence) for v in ends)
    h = joint.layouts.rebuild(
        graph, shape, g, cells, folds, [(o, confidence)], "crossing gables with returns"
    )
    if not h or any(len(v.get("faces", [])) != 2 for v in h["lines"]):
        return
    returns = []
    for j, foot in enumerate(feet):
        axis = LineString([ends[j] / g, foot / g])
        if not shape.buffer(1e-6).covers(axis):
            return
        faces = [
            f["id"]
            for f in h["roofFaces"]
            if Polygon(f["ring"], f["holes"]).boundary.buffer(1e-5).covers(axis)
        ]
        if len(faces) != 2 or set(faces) != set(h["lines"][4 + j]["faces"]):
            return
        returns.append(
            dict(
                points=list(map(list, axis.coords)),
                faces=faces,
                fromValley=h["lines"][4 + j]["id"],
                kind="possible step",
                reviewOnly=True,
            )
        )
    h["pitchReturns"] = returns
    h["jointPitches"] = dict(
        version=joint.VERSION,
        method="crossing gables with returns",
        sharedPoint=(o / g).tolist(),
        subpixelGapsM2=missing * g * g,
        confidence=confidence,
        score=fit["quality"],
        faces=8,
    )
    return h


def accept(fit, ctx, cut):
    fill = ctx.shape.area / ctx.shape.minimum_rotated_rectangle.area
    # The equal run assumes a central junction and no separate wing.
    crease = norm(fit["tips"][::2] - fit["centre"], axis=1)
    balance = np.minimum(crease[:2], crease[2:]) / np.maximum(crease[:2], crease[2:])
    return (
        balance.min() >= 0.82
        and fit["quality"] >= cut
        and fill >= 0.94
        and fit["confidence"] > 0.30
        and fit["creases"].min() > 0.35
        and fit["turns"].mean() > 0.38
        and fit["turns"].min() > 0.21
        and fit["straight"].mean() < 0.60
    )


@cache
def threshold():
    record = json.loads(POLICY.read_bytes())
    if record["code"] != joint.digest(Path(__file__)) or record["model"] != joint.digest(
        joint.MODEL.with_suffix(".json")
    ):
        raise ValueError("Changed gable detector")
    return record["minimum"]


def revise(b, photo, shape, g):
    if (
        b.get("jointPitches")
        or b.get("pitchReturns")
        or b.get("canopyEave")
        or b.get("shadowPlanes")
        or b.get("terraceSteps")
        or len(shape.exterior.coords) > 16
        or len(joint.base.planes.base.previous(b)) > 4
        or any(
            v["kind"] not in ("ridge", "hip", "valley") or len(v["points"]) != 2
            for v in b.get("lines", [])
        )
    ):
        return b
    ctx = joint.base.observe({**b, "branchPlanes": None}, photo, shape, g)
    if not ctx or ctx.shape.area / ctx.shape.minimum_rotated_rectangle.area < 0.94:
        return b
    data = geom.proposals(ctx)
    if data is None:
        return b
    fit = hypotheses(ctx, *data, joint.weights()[1])
    if not fit or not accept(fit, ctx, threshold()):
        return b
    # Do not replace an independent valley on another wing.
    rays = [LineString([fit["centre"], tip]) for tip in fit["ends"]]
    for line in joint.base.planes.base.previous(b):
        span = LineString(np.array(line["points"]) * g)
        if span.length > 1.0 and not any(
            span.intersection(ray.buffer(0.75)).length > 0.67 * span.length for ray in rays
        ):
            return b
    return build(b, shape, g, ctx, fit) or b


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    b = joint.for_scene(
        root, scene, photo, roof, g, graph, include_wing_spans=include_wing_spans, **options
    )
    if include_wing_spans != "joint-pitches" or options.get("lock_eave"):
        return b
    return revise(b, photo, joint.base.planes.base.first.active(roof, b), g)
