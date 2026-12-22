"""Check fold roles after the intersecting planes and their edges have been placed."""

import json
from functools import cache
from hashlib import sha256

import numpy as np
from shapely.geometry import LineString, Point

from . import roof_plane_intersections as planes
from .intersecting_pitch_evidence import units

norm = np.linalg.norm
VERSION = "plane-roles-v1"
MODEL = planes.MODEL.with_name(VERSION)


def eligible(graph, shape, g):
    return (
        not graph.get("planeRoles")
        and planes.can_fit({**graph, "planeIntersections": None}, shape, g)
        and not graph.get("planeIntersections", {}).get("drawn")
        and not graph.get("planeIntersections", {}).get("fitted")
        and not graph.get("valleyStops", {}).get("returns")
    )


def describe(graph, shape, g, photo):
    # Training and inference both see the *final* lines, not the survey,
    # plan IDs, country, tile or eave-to-survey alignment.
    edges = [q for q in graph["lines"] + graph.get("visibleSeams", []) if len(q["points"]) == 2]
    active = [
        q
        for q in edges
        if q["kind"] == "valley"
        or (q["kind"] == "unclassified" and (q.get("faces") or q.get("possibleKind") == "valley"))
    ]
    if not active:
        return [], None
    active = [q for q in active if LineString(q["points"]).length * g > 1.0]
    if not active:
        return [], None
    data = planes.parent.evidence(graph, photo, shape, g, planes.parent.weights()[1])
    if not data:
        return [], None
    votes, details = data
    rgb = np.asarray(photo.convert("RGB"))
    ring = np.asarray(shape.exterior.coords) * g
    axis = planes.frame(shape)
    paths = np.array([q["points"] for q in active]) * g
    rad = np.array([q["points"] for q in edges]) * g
    length = norm(rad[:, 0] - rad[:, 1], axis=1)
    kinds = np.array([q["kind"] for q in edges])
    output = []
    for q, p in zip(active, paths, strict=True):
        length_q = norm(p[1] - p[0])
        u = units(p[1] - p[0])
        d = details[q["id"]]
        f = [
            length_q,
            graph["roofForm"]["family"] == "mixed",
            np.max(abs(axis @ u)),
            d["outlet"],
            d["joint"],
            d["stop"],
            d["role"],
            d["peer"],
            d["image"],
            q["kind"] == "valley",
            bool(q.get("faces")),
            bool(q.get("openInFace")),
        ]
        dist = norm(p[:, None] - ring, axis=2).min(1)
        rim = np.array([shape.exterior.distance(Point(a / g)) * g for a in p])
        f.extend([min(dist), max(dist), min(rim), max(rim)])
        near = []
        for c in votes:
            a = c["start"]
            b = c["tip"]
            base = p[norm(p - a, axis=1).argmin()]
            t = p[norm(p - a, axis=1).argmax()]
            foot = norm(base - a)
            stop = norm(t - b)
            agreement = max(0, units(t - base) @ c["axis"])
            near.append(
                [
                    c["value"] * np.exp(-foot / 0.6) * agreement**8,
                    c["second"] * np.exp(-foot / 0.6) * agreement**8,
                    c["value"] * np.exp(-(stop + foot) / 0.65),
                    agreement * np.exp(-foot / 0.36),
                ]
            )
        f.extend(np.max(near, axis=0) if near else [0.0] * 4)
        neighbours = []
        for a, b in [p, p[::-1]]:
            dist = norm(rad - a, axis=2)
            other = rad[np.arange(len(rad)), dist.argmax(1)]
            accept = np.array([v is not q for v in edges]) & (length > 0.36)
            ds = dist.min(1)
            unit = units(other - a)
            cos = unit @ units(b - a)
            close = (ds < 0.16) & accept
            local = [
                close.sum(),
                np.sum(close & (kinds == "valley")),
                np.sum(close & (kinds == "ridge")),
                np.sum(close & (kinds == "hip")),
                abs(cos[close]).max(initial=0),
            ]
            for mask in [kinds == "ridge", kinds == "valley", kinds == "hip"]:
                gaps = np.where(mask & accept, ds, np.inf)
                w = np.exp(-gaps / 0.55)
                local.extend([w.max(), (w * cos).min(initial=0), (w * cos).max(initial=0)])
            neighbours.append(local)
        f.extend(np.min(neighbours, axis=0))
        f.extend(np.max(neighbours, axis=0))
        # Near-parallel duplicate draining to the same eave or to a step.
        overlap = abs(units(rad[:, 1] - rad[:, 0]) @ u)
        lateral = abs((rad - p[0]) @ (u[::-1] * [-1, 1])).mean(1)
        lo = (rad - p[0]) @ u
        fraction = np.clip(
            (np.minimum(length_q, lo.max(1)) - np.maximum(0, lo.min(1))) / length_q, 0, 1
        )
        w = fraction * np.exp(-lateral / 0.85) * overlap**16
        f.append(
            max(
                [0.0]
                + [
                    v
                    for v, q0 in zip(w, edges, strict=True)
                    if q0 is not q and q0["kind"] == "valley"
                ]
            )
        )
        output.append(f)

    def evidence(offset):
        x = planes.statistics(rgb, np.vstack([paths, paths[:, ::-1]]), g, offset)
        x1, x2 = np.split(x, 2)
        return (x1 + x2) / 2

    loc = graph.get("planeIntersections", {}).get("alignment")
    raw = evidence(np.zeros(2))
    aligned = evidence(np.array(loc["offset"])) if loc else raw
    chosen = [5, 6, 7, 8, 9, 10, 13, 14, 15, 19, 21, 23, 25]
    return active, np.column_stack(
        [output, raw[:, chosen], np.maximum(raw, aligned)[:, [5, 10, 14]]]
    ).astype("f4")


@cache
def weights():
    path = MODEL.with_suffix(".npz")
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    if (
        card["version"] != VERSION
        or sha256(path.read_bytes()).hexdigest() != card["sha256"]
        or card["parent"] != planes.weights()[0]["sha256"]
    ):
        raise ValueError("Unregistered final role check")
    with np.load(path, allow_pickle=False) as data:
        return card, {
            s: {k[len(s) + 1 :]: data[k] for k in data if k.startswith(s + "_")}
            for s in ("draw", "keep")
        }


def apply(graph, qs, x, card, keep, draw):
    threshold = card["keep"]
    review = {}
    for i, q in enumerate(qs):
        if q["kind"] != "valley" or q not in graph["lines"]:
            continue
        if x[i, 4] >= 0.25 or keep[i] >= threshold["portion"] or draw[i] >= threshold["cut"]:
            continue
        review[q["id"]] = dict(keep=round(float(keep[i]), 5), draw=round(float(draw[i]), 5))
    if not review:
        return graph
    seams = graph.get("visibleSeams", []) + [
        {
            **q,
            "kind": "unclassified",
            "possibleKind": "valley",
            "reviewOnly": True,
            "reviewReason": "Weak support for a valley at this boundary. Check the adjoining planes.",
        }
        for q in graph["lines"]
        if q["id"] in review
    ]
    return {
        **graph,
        "lines": [v for v in graph["lines"] if v["id"] not in review],
        "visibleSeams": seams,
        "faceAudit": {
            **graph.get("faceAudit", {}),
            "status": "needs review",
            "uncertainBoundaries": len(seams),
        },
        "planeRoles": dict(version=VERSION, review=review),
    }


def revise(graph, photo, shape, g):
    if not eligible(graph, shape, g) or not planes.base.previous(graph):
        return graph
    qs, x = describe(graph, shape, g, photo)
    if not qs:
        return graph
    card, w = weights()
    prob = planes.parent.parent.parent.probability
    return apply(graph, qs, x, card, prob(x, w["keep"]), prob(x, w["draw"]))


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    h = planes.for_scene(
        root, scene, photo, roof, g, graph, include_wing_spans=include_wing_spans, **options
    )
    if include_wing_spans != "plane-intersections" or options.get("lock_eave"):
        return h
    return revise(h, photo, planes.base.first.active(roof, h), g)
