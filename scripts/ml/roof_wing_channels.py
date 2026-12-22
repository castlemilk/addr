"""Detect complete valleys where roof wings meet using the drawing, aerial and optional surface."""

import json
from functools import lru_cache

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from . import roof_shape_model as previous
from . import roof_shape_valley_check as support
from . import roof_wing_channel_geometry as geometry
from .measured_valley_branches import sample
from .roof_fold_evidence import Evidence

VERSION = "roof-wing-channels-v48"
CARD = previous.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
DIGEST, parent = previous.DIGEST, previous.parent


def signature():
    return dict(
        engine=DIGEST(__file__),
        geometry=DIGEST(geometry.__file__),
        parent=DIGEST(previous.CARD),
        weights=DIGEST(WEIGHTS),
    )


def registered():
    previous.registered()
    card = json.loads(CARD.read_bytes())
    if card["version"] != VERSION or signature() != card["sha256"]:
        raise ValueError("Wing channel checkpoint has changed")
    return card


def features(obs, rows, recess, graph):
    if not rows:
        return np.empty((0, 0))
    g = obs.g
    p = np.asarray([q["points"] for q in rows], dtype=float)
    d = p[:, 1] - p[:, 0]
    length = np.linalg.norm(d, axis=1).clip(0.001)
    u = d / length[:, None]
    features = [obs.matrix(p)] if obs.profile.height is None else [support.path_features(obs, p)]
    # Compare a broad change between two surfaces with a narrow stripe or repetitive panel texture.
    xy = p[:, :1] + np.linspace(0.08, 0.92, 15)[None, :, None] * d[:, None, :]
    n = (u[:, ::-1] * [-1, 1])[:, None, :]
    pix = xy - obs.profile.origin
    for radius in (0.24, 0.55, 1.1):
        left = sample(obs.gray, pix + n * radius / g)
        right = sample(obs.gray, pix - n * radius / g)
        outer_left = sample(obs.gray, pix + n * 1.65 * radius / g)
        outer_right = sample(obs.gray, pix - n * 1.65 * radius / g)
        delta = np.abs(left - right)
        noise = (np.abs(left - outer_left) + np.abs(right - outer_right)) * 0.5
        features.extend(
            v[:, None]
            for v in [
                np.quantile(delta, 0.2, axis=1),
                np.mean(delta > noise + 0.012, axis=1),
                np.mean(np.minimum(3, delta / (noise + 0.025)), axis=1),
                np.std(left - right, axis=1),
            ]
        )
    eave = np.array([[obs.roof.boundary.distance(Point(v)) * g for v in path] for path in p])
    near = np.argmin(eave, axis=1)
    ar = np.arange(len(p))
    f = [np.log1p(length * g), eave.min(1), eave.max(1)]
    if recess:
        corners = np.array([c[0] for c in recess])
        da = np.linalg.norm(p[:, :, None] - corners, axis=-1) * g
        ends, which = np.unravel_index(da.reshape(len(p), -1).argmin(1), da.shape[1:])
        direction = np.array([c[1] for c in recess])[which]
        corner_stats = np.array([c[2] for c in recess])[which]
        outgoing = (1 - 2 * ends)[:, None] * u
        f.extend(
            [
                np.min(da, axis=(1, 2)),
                np.einsum("ij,ij->i", outgoing, direction),
                corner_stats[:, 0],
                corner_stats[:, 1],
                corner_stats[:, 6],
            ]
        )
    else:
        f += [np.full(len(p), v) for v in (40.0, 0.0, 0.0, 0.0, 0.0)]
    axes = np.concatenate(
        [obs.rim, np.asarray([v for q in graph["lines"] for v in q["points"]]).reshape(-1, 2)]
    )
    targets = np.linalg.norm(p[:, :, None] - axes, axis=-1).min(-1) * g
    f.extend(
        [
            targets[ar, near],
            targets[ar, 1 - near],
            np.full(len(p), obs.roof.area * g * g),
            np.full(len(p), obs.roof.area / max(0.01, obs.roof.convex_hull.area)),
            np.full(len(p), len(recess)),
        ]
    )
    faces = {q["id"]: Polygon(q["ring"], q["holes"]) for q in graph["roofFaces"]}
    flags = [
        [
            q["support"],
            *(q["kind"] == k for k in ("cut", "existing", "border")),
            *(k in q.get("sources", []) for k in ("corner", "joint", "height", "photo")),
            *(q.get("role") == k for k in ("ridge", "hip", "valley")),
            (faces[q["owner"]].area * g * g if "owner" in q else 0),
        ]
        for q in rows
    ]
    return np.nan_to_num(np.column_stack([*features, *f, flags]), nan=0, posinf=1000, neginf=-1000)


def observations(im, roof, g, graph, surface=None):
    obs = Evidence(im, roof, g, surface)
    mode = "aerial" if obs.profile.height is None else "measured"
    rows, recess = geometry.proposals(obs, graph)
    return mode, rows, features(obs, rows, recess, graph)


def actions(rows, pred):
    offers = []
    for i, (r, pr) in enumerate(zip(rows, pred, strict=True)):
        valley, other = pr
        if r["kind"] == "existing":
            if r["role"] == "valley":
                offers.append(("withhold", 1 - valley, i))
            else:
                offers.append(("relabel", valley * (1 - 0.6 * other), i))
        else:
            offers.append(("add", valley * (1 - 0.5 * other), i))
    return offers


def apply(base, rows, offers, policy, g):
    changes = []
    graph = base
    for action, score, j in sorted(offers, key=lambda x: -x[1]):
        cut = policy.get(action)
        if cut is None or score < cut:
            continue
        q = rows[j]
        if action in ("withhold", "relabel"):
            row = next((r for r in graph["lines"] if r["id"] == q["uid"]), None)
            if row is None:
                continue
            if action == "withhold":
                hidden = {**row, "kind": "unclassified", "reviewReason": "weak valley support"}
                graph = {
                    **graph,
                    "lines": [r for r in graph["lines"] if r["id"] != row["id"]],
                    "visibleSeams": [*graph.get("visibleSeams", []), hidden],
                }
            else:
                graph = {
                    **graph,
                    "lines": [
                        {**r, "kind": "valley", "source": "wing channel"}
                        if r["id"] == row["id"]
                        else r
                        for r in graph["lines"]
                    ],
                }
        else:
            path = q["points"]
            prior = [r["points"] for r in graph["lines"]]
            if support.agreement([path], prior, g)[0] > 0.34:
                continue
            if q["kind"] == "border":
                names = q["faces"]
                # A previous cut may have changed the original pair of neighbouring faces.
                roof_faces = {f["id"]: Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]}
                edge = LineString(path)
                neighbours = [
                    uid
                    for uid, face in roof_faces.items()
                    if any(uid == k or uid.startswith(k + "/") for k in names)
                    and face.boundary.buffer(0.025 / g).covers(edge)
                ]
                if len(neighbours) != 2:
                    continue
                tag = geometry.key_for(path)
                hidden = [
                    r
                    for r in graph.get("visibleSeams", [])
                    if support.agreement([r["points"]], [path], g)[0] < 0.84
                ]
                graph = {
                    **graph,
                    "visibleSeams": hidden,
                    "lines": [
                        *graph["lines"],
                        dict(
                            id="wing-border-" + tag,
                            kind="valley",
                            points=path,
                            faces=neighbours,
                            score=round(float(score), 4),
                            source="wing channel",
                        ),
                    ],
                }
            else:
                new = geometry.split_channel(graph, q, g, score)
                if new is None:
                    continue
                graph = new
        changes.append((action, j))
    if changes:
        graph = {
            **graph,
            "faceAudit": {
                **graph.get("faceAudit", {}),
                "uncertainBoundaries": len(graph.get("visibleSeams", [])),
            },
        }
    return graph, changes


@lru_cache(maxsize=2)
def heads(sha):
    if DIGEST(WEIGHTS) != sha:
        raise ValueError("Channel weights differ")
    with np.load(WEIGHTS, allow_pickle=False) as data:
        return {
            m: {k[len(m) + 1 :]: data[k] for k in data if k.startswith(m + "_")}
            for m in ("aerial", "measured")
        }


def revise(im, roof, g, base, surface=None):
    card = registered()
    mode, rows, x = observations(im, roof, g, base, surface)
    offers = (
        actions(rows, previous.estimates(x, heads(card["sha256"]["weights"])[mode]))
        if len(rows)
        else []
    )
    graph, changes = apply(base, rows, offers, card["policy"][mode], g)
    return {
        **graph,
        "version": VERSION,
        "checkpointSha256": DIGEST(CARD),
        "wingChannels": [a for a, _ in changes],
    }


def predict(im, roof, g, surface=None):
    return revise(im, roof, g, previous.predict(im, roof, g, surface), surface)


def complete(im, roof, g, field, previous_graph, base, surface=None):
    return revise(
        im, roof, g, previous.complete(im, roof, g, field, previous_graph, base, surface), surface
    )
