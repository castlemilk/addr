"""Joint inference for the pitches of a crossing or abutting pair of gables."""

import json
from functools import cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from . import roof_checked_branches as parent
from . import roof_junction_geometry as geometry
from . import roof_valley_layouts as layouts

VERSION = "joint-pitches-v1"
base = parent.trial
MODEL = base.MODEL.with_name(VERSION)
norm = np.linalg.norm


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@cache
def weights():
    file = MODEL.with_suffix(".npz")
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    if (
        card["version"] != VERSION
        or card["sha256"] != digest(file)
        or card["features"] != digest(Path(geometry.__file__))
        or card["parent"] != base.weights()[0]["sha256"]
        or card["guard"] != digest(Path(parent.__file__))
        or card["inference"] != digest(Path(__file__))
    ):
        raise ValueError("Unregistered junction model")
    with np.load(file, allow_pickle=False) as f:
        return card, dict(f)


def rank(x, w):
    # Each score uses the direct crease, both ridges bounding its sector,
    # the two neighbouring sectors and the opposite slope.
    prob = base.planes.parent.parent.parent.probability
    p = prob(x.reshape(-1, x.shape[-1]), w).reshape(-1, 4)
    span = x[:, :, 0]
    crests = x[:, :, 23] + x[:, :, 46]
    cross = (
        span.mean(1) + 0.38 * span.min(1) + 0.24 * crests.mean(1) + 0.24 * np.log(0.04 + p).mean(1)
    )

    def pair(q):
        return q + np.roll(q, -1, axis=1)

    # A single abutting gable needs two valleys, a connecting crest
    # and the uninterrupted main crest, with no mirrored V behind it.
    tee = (
        0.40 * pair(p)
        + 0.33 * pair(span)
        + 0.12 * pair(crests)
        - 0.15 * np.roll(pair(span), 2, axis=1)
    )
    return p, cross, tee


def junction(x, weights, policy):
    p, cross, tee = rank(x, weights)
    i = int(cross.argmax())
    span = x[:, :, 0]
    fill = x[i, 0, -4]
    if (
        fill >= 0.86
        and cross[i] >= policy["cross"]
        and span[i].min() >= 0.29
        and p[i].min() >= 0.30
    ):
        return i, list(range(8)), float(p[i].mean()), float(cross[i])
    if fill < 0.82 or cross[i] > 0.71:
        return
    k, j = map(int, np.unravel_index(tee.argmax(), tee.shape))
    arms = [j, (j + 1) % 4]
    far = [(j + 2) % 4, (j + 3) % 4]
    if (
        tee[k, j] >= policy["tee"]
        and p[k, arms].min() > 0.58
        and span[k, arms].min() > 0.38
        and span[k, far].max() < 0.24
        and p[k, far].max() < 0.32
    ):
        return k, [(2 * j + r) % 8 for r in range(5)], float(p[k, arms].mean()), float(tee[k, j])


def partition(ring, centre, ends):
    """Partition the actual polygon. Keep the eave returns between consecutive rays."""
    rim = LineString(np.vstack([ring, ring[0]]))
    lengths = np.r_[0.0, np.cumsum(norm(np.diff(np.array(rim.coords), axis=0), axis=1))][:-1]
    cuts = np.array([rim.project(Point(tip)) for tip in ends])
    if abs(np.sum((np.roll(cuts, -1) - cuts) % rim.length) - rim.length) > 1e-5:
        return
    cells = []
    for j, start in enumerate(cuts):
        k = (j + 1) % len(cuts)
        dist = (lengths - start) % rim.length
        ids = np.argsort(dist)
        ids = ids[(dist[ids] > 1e-7) & (dist[ids] < (cuts[k] - start) % rim.length - 1e-7)]
        cell = np.vstack([centre, ends[j], ring[ids], ends[k]])
        polygon = Polygon(cell)
        if not polygon.is_valid or polygon.area < 0.18:
            return
        cells.append(cell)
    return cells


def construct(b, shape, g, ctx, centre, tips, order, confidence, score):
    """Replace a conflicting drawing atomically, only for a closed, connected fit."""
    ends = tips[order]
    kinds = ["valley" if i % 2 else "ridge" for i in order]
    rays = [LineString([centre, tip]) for tip in ends]
    existing = base.planes.base.previous(b)
    if len(existing) >= kinds.count("valley"):
        return
    # Preserve other junctions. No independent branch may disappear in a re-fit.
    for v in existing:
        line = LineString(np.array(v["points"]) * g)
        if not any(
            kind == "valley" and line.intersection(ray.buffer(0.72)).length > 0.65 * line.length
            for kind, ray in zip(kinds, rays, strict=True)
        ):
            return
    cells = partition(ctx.ring, centre, ends)
    if cells is None:
        return
    mode = "crossing gables" if len(order) == 8 else "abutting gable"
    folds = [(kind, [centre, tip], confidence) for kind, tip in zip(kinds, ends, strict=True)]
    result = layouts.rebuild(b, shape, g, cells, folds, [(centre, confidence)], mode)
    if not result or any(len(v.get("faces", [])) != 2 for v in result["lines"]):
        return
    # Exclude a subtly clipped ray through a courtyard and open or crossed facets.
    if any(
        norm(tip - np.array(v["points"][-1]) * g) > 1.0e-6
        for v, tip in zip(result["lines"], ends, strict=True)
    ):
        return
    result["jointPitches"] = dict(
        version=VERSION,
        method=mode,
        confidence=confidence,
        score=score,
        sharedPoint=(centre / g).tolist(),
        faces=len(cells),
        replaces=[dict(id=v["id"], kind=v["kind"]) for v in b["lines"]],
    )
    return result


def eligible(b, shape, g):
    return (
        not b.get("jointPitches")
        and not b.get("shadowPlanes")
        and not b.get("canopyEave")
        and not b.get("terraceSteps")
        and not b.get("roofAttachments")
        and len(base.planes.base.previous(b)) < 4
        and base.eligible({**b, "branchPlanes": None}, shape, g)
        and not any(
            v.get("kind") not in ("ridge", "valley", "hip") or len(v["points"]) != 2
            for v in b["lines"]
        )
    )


def revise(b, photo, shape, g):
    if not eligible(b, shape, g):
        return b
    ctx = base.observe({**b, "branchPlanes": None}, photo, shape, g)
    result = geometry.proposals(ctx)
    if result is None:
        return b
    card, tree = weights()
    o, tips, x = result
    chosen = junction(x, tree, card["policy"])
    if chosen is not None:
        k, order, confidence, score = chosen
        h = construct(b, shape, g, ctx, o[k], tips[k], order, confidence, score)
        if h:
            return h
    return b


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    trial = include_wing_spans == "joint-pitches"
    b = parent.for_scene(
        root,
        scene,
        photo,
        roof,
        g,
        graph,
        include_wing_spans="branch-planes" if trial else include_wing_spans,
        **options,
    )
    if not trial or options.get("lock_eave"):
        return b
    return revise(b, photo, base.planes.base.first.active(roof, b), g)
