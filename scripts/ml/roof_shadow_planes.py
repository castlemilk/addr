"""Check occluded eave returns and rebuild the intersecting planes as a unit."""

import json
from functools import cache
from hashlib import sha256

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize

from . import roof_plane_roles as parent
from . import roof_shadow_evidence as core
from . import roof_shadow_wings as wings
from .intersecting_pitch_evidence import cross, units

VERSION = "shadow-planes-v1"
MODEL = parent.MODEL.with_name(VERSION)
WING = MODEL.with_name("shadow-wings-v1.npz")
planes = core.planes
norm = np.linalg.norm


@cache
def weights():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    path = MODEL.with_suffix(".npz")
    if (
        card["version"] != VERSION
        or card["parent"] != parent.weights()[0]["sha256"]
        or card["wing"]["sha256"] != sha256(WING.read_bytes()).hexdigest()
        or card["wing"]["parent"] != planes.weights()[0]["sha256"]
        or card["wing"]["train"]["source"] != card["train"]["source"]
        or sha256(path.read_bytes()).hexdigest() != card["sha256"]
    ):
        raise ValueError("Unregistered plane fit")
    with np.load(path, allow_pickle=False) as w:
        return card, dict(w)


@cache
def wing_weights():
    with np.load(WING, allow_pickle=False) as w:
        return dict(w)


def closed_cells(plan, g):
    """All creases must separate two cells, all eaves exactly one."""
    p = plan.points
    n = plan.n
    rim = Polygon(p[:n])
    arcs = [(i, (i + 1) % n) for i in range(n)] + [(a, b) for a, b, _ in plan.edges]
    segments = [LineString(p[[a, b]]) for a, b in arcs]
    if min(s.length for s in segments) < 0.10:
        return
    cells = list(polygonize(segments))
    if len(cells) != n or abs(sum(c.area for c in cells) - rim.area) > 0.00001:
        return
    faces = []
    owners = {}
    for i, c in enumerate(cells):
        if (
            c.interiors
            or c.area < 0.09
            or not c.is_valid
            or not rim.covers(c.representative_point())
        ):
            return
        key = f"face-{i + 1}"
        coords = list(c.exterior.coords)
        for u, v in zip(coords, coords[1:], strict=False):
            owners.setdefault(frozenset((u, v)), []).append(key)
        faces.append(
            dict(
                id=key, ring=(np.array(coords[:-1]) / g).tolist(), holes=[], areaM2=round(c.area, 4)
            )
        )
    ids = [owners.get(frozenset((tuple(p[i]), tuple(p[j]))), []) for i, j in arcs]
    if any(len(a) != (1 if i < n else 2) for i, a in enumerate(ids)):
        return
    return faces, ids[n:]


def shadow_keypoints(b, plan, g, correction):
    ring = plan.points[: plan.n] / g
    u = units(np.roll(ring, -1, axis=0) - ring)
    bends = cross(np.roll(u, 1, axis=0), u)
    corners = []
    distances = norm(ring[:, None] - np.asarray(correction["corners"]), axis=2)
    corrected = distances.min(1) < 0.01
    start = int(np.flatnonzero(corrected & np.roll(corrected, -1))[0])
    for i, p in enumerate(ring):
        revised = corrected[i]
        corners.append(
            dict(
                vertex=i,
                point=p.tolist(),
                original=correction["previous"][int(distances[i].argmin())]
                if revised
                else p.tolist(),
                kind="inside" if bends[i] < 0 else "outside",
                status="shadow-correction" if revised else "uncertain",
            )
        )
    return {
        **b.get("eaveKeypoints", {}),
        "source": VERSION,
        "corners": corners,
        "ring": ring.tolist(),
        "holes": [],
        "applied": True,
        "moved": [
            dict(
                edge=start,
                inwardM=correction["insetM"],
                support=correction["consistentRows"] / correction["rows"],
            )
        ],
    }


def assemble(b, g, plan, cells, scores, allowed, correction):
    faces, owners = cells
    lines = []
    seams = []
    peaks = set()
    for i, (a, z, kind) in enumerate(plan.edges):
        path = plan.points[[a, z]] / g
        q = dict(
            id=f"fit-{a}-{z}",
            points=path.tolist(),
            faces=owners[i],
            source="joint plane fit",
            kind=kind,
        )
        if kind == "ridge":
            peaks.update((a, z))
        if i in scores:
            q["score"] = round(float(scores[i]), 5)
        if kind == "unclassified" or (kind == "valley" and i not in allowed):
            seams.append(
                {
                    **q,
                    "kind": "unclassified",
                    "possibleKind": kind,
                    "reviewOnly": True,
                    "reviewReason": "Check the role of this shared boundary.",
                }
            )
        else:
            lines.append(q)
    h = {
        **b,
        "lines": lines,
        "visibleSeams": seams,
        "roofFaces": faces,
        "apexes": [
            dict(id=f"fit-{k}", point=(plan.points[k] / g).tolist(), score=1.0)
            for k in sorted(peaks)
        ],
        "faceAudit": dict(status="needs review", uncertainBoundaries=len(seams), openFolds=0),
    }
    if correction:
        h["eaveKeypoints"] = shadow_keypoints(b, plan, g, correction)
    return h


def support(paths, lines):
    """Bidirectional overlap with prior valleys from the same return."""
    if len(lines) == 0:
        return np.zeros((len(paths), 0), bool)
    a, b = paths.transpose(1, 0, 2)
    same = norm(lines[None, :, 0] - a[:, None], axis=2) <= norm(
        lines[None, :, 1] - a[:, None], axis=2
    )
    c = np.where(same[:, :, None], lines[None, :, 0], lines[None, :, 1])
    d = np.where(same[:, :, None], lines[None, :, 1], lines[None, :, 0])
    ray = units(b - a)[:, None]
    return (
        (norm(c - a[:, None], axis=2) < 0.69)
        & ((units(d - c) * ray).sum(2) > 0.94)
        & (abs(cross(ray, d - a[:, None])) < 0.98)
        & (norm(d - b[:, None], axis=2) < 1.95)
    )


def accounted(paths, lines):
    """A refit may replace duplicates, never an unrelated valley."""
    if not len(lines):
        return True
    # Multiple cutbacks near the same return may explain a single axis.
    delta = norm(paths[:, None, :, None] - lines[None, :, None, :], axis=4)
    near = delta.min((2, 3))
    far = np.maximum(delta.min(2).max(2), delta.min(3).max(2))
    u = units(paths[:, 1] - paths[:, 0])
    v = units(lines[:, 1] - lines[:, 0])
    return bool(((near < 1.95) & (far < 2.2) & (abs(u @ v.T) > 0.82)).any(0).all())


def eligible(graph, shape, g):
    return (
        not graph.get("shadowPlanes")
        and planes.can_fit({**graph, "planeIntersections": None}, shape, g)
        and not any(
            q.get("humanEdited")
            or q.get("checked")
            or q.get("source") in ("manual", "reviewer", "human")
            for q in graph.get("roofFaces", [])
            + graph.get("apexes", [])
            + graph.get("visibleSeams", [])
            + graph.get("lines", [])
            + [graph.get("eaveKeypoints") or {}]
        )
    )


def propose(b, photo, shape, g, w):
    if not eligible(b, shape, g):
        return
    pair = wings.attached(b, photo, shape, g, wing_weights())
    if pair:
        return dict(pair=pair)
    fit = b.get("planeIntersections", {}).get("alignment")
    offset = np.array(fit["offset"] if fit else [0.0, 0.0])
    pitched = b["roofForm"]["family"] == "pitched"
    shadow = core.shadow_return(photo, shape, g, offset) if pitched else None
    roof, correction = shadow or (shape, None)
    batch = core.bank(photo, roof, g, offset)
    if not batch:
        return
    plan, indices, paths, x = batch
    prob = planes.parent.parent.parent.probability(x, w)
    previous = planes.base.previous(b)
    old = np.asarray([v["points"] for v in previous]) * g
    matched = support(paths, old)
    keep = matched.any(1)
    # The same physical corner can have two prior claims. One consistent
    # solution replaces both only when the other planes support a rebuild.
    plausibility = prob.copy()
    plausibility[keep] = np.maximum(0.33, prob[keep])
    assembly = None
    if pitched and accounted(paths, old) and (correction or len(paths) > 1) and prob.max() >= 0.32:
        assembly = closed_cells(plan, g)
    return dict(
        plan=plan,
        indices=indices,
        paths=paths,
        prob=prob,
        cells=assembly,
        correction=correction,
        cornersM=np.asarray(correction["corners"]) * g if correction else None,
        keep=keep,
        oldScores=[
            (v["id"], float(prob[matched[:, i]].max()))
            for i, v in enumerate(previous)
            if matched[:, i].any() and v.get("source") == "pitched layout for review"
        ],
        claimed=matched.any(0),
        consistent=bool(
            len(previous) == len(paths)
            and np.all(matched.sum(0) == 1)
            and np.all(matched.sum(1) == 1)
        ),
        plausibility=plausibility,
    )


def choice(q, policy):
    if not q:
        return
    if q.get("pair"):
        return ("wing", ())
    prob = q["prob"]
    keep = q["keep"]
    claimed = q["claimed"]
    cover = q["plausibility"]
    if q["correction"]:
        # Never cut a corner if it leaves a dangling edge or if the new
        # reflex vertex cannot support a high-confidence junction.
        near = norm(q["paths"][:, 0, None] - q["cornersM"][None], axis=2).min(1) < 0.05
        if q["cells"] and claimed.all() and (prob[near] > 0.67).any() and (cover > 0.16).all():
            return ("joint", tuple(q["indices"]))
        return
    if (
        q["cells"]
        # A competing geometry is only a repair when there are duplicates,
        # a displaced eave (above), or a positively supported attached wing.
        # A second hip solution alone cannot prove an additional valley.
        and len(claimed) > len(prob)
        and prob.max() >= policy["peak"]
        and cover.min() >= policy["minArm"]
        and cover.mean() >= 0.37
        and (claimed.all() or (keep.sum() >= 2 and len(claimed) - claimed.sum() <= 2))
        and (not keep.all() or not claimed.all())
    ):
        return ("joint", tuple(q["indices"]))
    extra = tuple(i for i in np.argsort(-prob) if not keep[i] and prob[i] >= policy["single"])
    if extra:
        return ("arm", extra)
    # Preserve a one-to-one set of supported plane intersections even
    # where the reflected light on one facet has little contrast.
    if q["consistent"]:
        return
    weak = tuple(key for key, value in q["oldScores"] if value < policy["weak"])
    if weak:
        return ("review", weak)


def apply(graph, shape, g, q, key):
    if not key:
        return graph
    mode, selected = key
    if mode == "wing":
        h, value = q["pair"]
        return {**h, "shadowPlanes": dict(version=VERSION, mode=mode, score=round(value, 5))}
    scores = dict(zip(q["indices"], q["prob"], strict=True))
    if mode == "joint":
        h = assemble(graph, g, q["plan"], q["cells"], scores, set(selected), q["correction"])
    elif mode == "review":
        uncertain = [
            {
                **line,
                "kind": "unclassified",
                "possibleKind": "valley",
                "reviewOnly": True,
                "reviewReason": "The aerial and adjacent planes give weak support to the valley type.",
            }
            for line in graph["lines"]
            if line["id"] in selected
        ]
        seams = graph.get("visibleSeams", []) + uncertain
        h = {
            **graph,
            "lines": [line for line in graph["lines"] if line["id"] not in selected],
            "visibleSeams": seams,
            "faceAudit": {
                **graph.get("faceAudit", {}),
                "status": "needs review",
                "uncertainBoundaries": len(seams),
            },
        }
    else:
        h = graph
        for i in selected:
            h = planes.add_arm(h, shape, g, q["paths"][i], q["prob"][i]) or h
        if h is graph:
            return graph
        h = {
            **h,
            "faceAudit": {
                **h.get("faceAudit", {}),
                "status": "needs review",
                "openFolds": sum(bool(line.get("openInFace")) for line in h["lines"]),
                "uncertainBoundaries": len(h.get("visibleSeams", [])),
            },
        }
    return {
        **h,
        "shadowPlanes": dict(
            version=VERSION,
            mode=mode,
            correction=q["correction"],
            scores=[round(float(p), 4) for p in q["prob"]],
        ),
    }


def revise(graph, photo, shape, g):
    if not eligible(graph, shape, g):
        return graph
    card, w = weights()
    q = propose(graph, photo, shape, g, w)
    return apply(graph, shape, g, q, choice(q, card["policy"]))


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    trial = include_wing_spans == "shadow-planes"
    b = parent.for_scene(
        root,
        scene,
        photo,
        roof,
        g,
        graph,
        include_wing_spans="plane-intersections" if trial else include_wing_spans,
        **options,
    )
    if not trial or options.get("lock_eave"):
        return b
    return revise(b, photo, planes.base.first.active(roof, b), g)
