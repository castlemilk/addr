"""Keep the measured length of an established valley when the whole-line test is uncertain."""

import json
from functools import lru_cache

import numpy as np
from shapely.geometry import LineString, Polygon

from . import roof_simple_valleys as shape
from .valley_branches import tree_scores

VERSION = "gable-valley-length-v43.1"
CARD = shape.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
DIGEST = shape.DIGEST
parent = shape.parent


def identity():
    return dict(engine=DIGEST(__file__), weights=DIGEST(WEIGHTS), shape=DIGEST(shape.CARD))


@lru_cache(maxsize=1)
def _load(raw, hashes):
    c = json.loads(raw)
    if c["sha256"] != dict(hashes) or c["version"] != VERSION:
        raise ValueError("Invalid registered length model")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        heads = {
            n: {k[len(n) + 1 :]: f[k] for k in f if k.startswith(n + "_")}
            for n in ("native", "measured")
        }
    return c["policy"], heads


def registered():
    shape.registered()
    return _load(CARD.read_bytes(), tuple(identity().items()))


def describe(x, rise, count, length, native_weights, measured_weights):
    def summarize(features, rises, weights):
        station = tree_scores(features, weights)
        ends = np.cumsum(count)
        return np.stack(
            [
                shape.line_features(station[a:b], rises[a:b] if rises is not None else None, le)
                for a, b, le in zip(np.r_[0, ends[:-1]], ends, length, strict=True)
            ]
        )

    rgb = summarize(x[:, :27], None, native_weights)
    return rgb, None if rise is None else np.column_stack(
        (rgb, summarize(x, rise, measured_weights))
    )


def attach(line, graph, faces, g):
    path = LineString(line["points"])
    if path.length < 0.05 / g:
        return None
    owners = [f for f, b in faces.items() if path.intersection(b).length >= 0.991 * path.length]
    if len(owners) != 2:
        return None
    p = np.asarray(line["points"])
    old = np.array([q["points"] for q in graph["lines"]]).reshape(-1, 2, 2)
    if parent.aligned(p, old, g) >= 0.56:
        return None
    return {**line, "faces": owners, "source": VERSION}


def revise(im, roof, g, base, straight, baseline, graph, surface=None):
    policy, heads = registered()
    present = {q["id"] for q in graph["lines"]}
    base_ids = {q["id"] for q in baseline["lines"] if q["kind"] == "valley"}
    old = parent.points(base, "valley")
    options = [q for q in straight["lines"] if q["kind"] == "valley"]
    if not options:
        return {
            **graph,
            "version": VERSION,
            "checkpointSha256": DIGEST(CARD),
            "valleyLengthChanges": [],
        }
    obs = shape.sections.RoofProfile(im, roof, g, surface)
    stations = [obs.stations(q["points"]) for q in options]
    pts, dirs = (np.concatenate(z) for z in zip(*stations, strict=True))
    rgb, fused, rise = obs.features(pts, dirs)
    lengths = np.array([np.linalg.norm(p[-1] - p[0]) * g for p, _ in stations])
    count = np.array([len(p) for p, _ in stations])
    _, site = shape.registered()
    x, z = describe(
        rgb if fused is None else fused,
        rise,
        count,
        lengths,
        site["native_site"],
        site["measured_site"],
    )
    mode = "native" if fused is None else "measured"
    pred = np.clip(tree_scores(x if z is None else z, heads[mode]), 0, 1) * lengths
    rule = policy[mode]
    faces = {
        f["id"]: Polygon(f["ring"], f["holes"]).boundary.buffer(0.024 / g)
        for f in graph["roofFaces"]
    }
    lines = list(graph["lines"])
    changed = []
    removed = set()
    advanced = dict(graph, lines=lines)
    seams = list(graph.get("visibleSeams", []))
    for q, metres in zip(options, pred, strict=True):
        uid = q["id"]
        stable = shape.prior.held_before(np.asarray(q["points"]), old, g)
        if uid in present:
            # A direct, surviving connection in a reconstructed gable retains its structural role.
            if (
                uid in base_ids
                and not stable
                and metres < rule["newVeto"]
                and not any(uid in fork["arms"] for fork in graph.get("gableJunctions", []))
            ):
                removed.add(uid)
                seams.append(
                    {
                        **q,
                        "kind": "unclassified",
                        "reviewReason": "insufficient supported valley length",
                    }
                )
                changed.append(dict(line=uid, action="deferred", expectedM=round(float(metres), 3)))
            continue
        if uid in base_ids:
            threshold = rule["incumbent"] if stable else rule["newRestore"]
        else:
            # An earlier rejected crease needs a strongly supported length and established geometry.
            if not stable or mode == "native":
                continue
            threshold = rule["strong"]
        if metres < threshold:
            continue
        restored = attach(q, advanced, faces, g)
        if restored is not None:
            lines.append(restored)
            changed.append(dict(line=uid, action="restored", expectedM=round(float(metres), 3)))
    lines = [q for q in lines if q["id"] not in removed]
    now = {q["id"] for q in lines}
    seams = [q for q in seams if q["id"] not in now]
    return {
        **graph,
        "lines": lines,
        "visibleSeams": seams,
        "version": VERSION,
        "checkpointSha256": DIGEST(CARD),
        "status": "straight gables with valley length calibration",
        "valleyLengthChanges": changed,
        "gableJunctions": shape.drain_forks(lines, g),
        "deferredValleys": sum(q["id"] not in now for q in options),
        "faceAudit": {**graph.get("faceAudit", {}), "uncertainBoundaries": len(seams)},
    }


def complete(im, roof, g, field, previous, base, surface=None):
    baseline = shape.prior.complete(im, roof, g, field, previous, base)
    graph = shape.complete(im, roof, g, field, previous, base, surface, checked=baseline)
    return revise(im, roof, g, base, previous, baseline, graph, surface)


def predict(im, roof, g, surface=None):
    joint = parent.parent
    field = joint.plane.field_model.infer(im, roof, g)
    optical = joint.joins.aerial.predict(im, roof, g)
    planes = joint.plane.predict(im, roof, g, field=field)
    roles = joint.parent.parent.parent.classify(
        joint.joins.choose(im, roof, g, optical, planes, field), roof, g, field
    )
    early = joint.parent_drawing(im, roof, g, field, optical, roles)
    base = joint.complete(im, roof, g, field, early, optical)
    return complete(
        im, roof, g, field, parent.complete(im, roof, g, field, base, early), base, surface
    )
