"""Retain supported valleys when changing roof form and review weak new channels."""

import json
from functools import lru_cache

import numpy as np
from shapely.geometry import Point

from . import roof_shape_model as previous
from .measured_valley_branches import sample
from .roof_fold_evidence import Evidence

VERSION = "roof-shapes-v47-1"
CARD = previous.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
DIGEST, parent = previous.DIGEST, previous.parent


def signature():
    return dict(engine=DIGEST(__file__), previous=DIGEST(previous.CARD), weights=DIGEST(WEIGHTS))


def registered():
    previous.registered()
    card = json.loads(CARD.read_bytes())
    if card["version"] != VERSION or card["sha256"] != signature():
        raise ValueError("Valley check changed")
    return card


def path_features(obs, paths):
    ps = np.array(paths).reshape(-1, 2, 2)
    if not len(ps) or obs.profile.height is None:
        return None
    p = obs.profile
    d = ps[:, 1] - ps[:, 0]
    length = np.linalg.norm(d, axis=1).clip(1e-8)
    n = d[:, ::-1] * [-1, 1] / length[:, None]
    stations = ps[:, :1] + np.linspace(0.08, 0.92, 15)[None, :, None] * d[:, None]
    pix = (stations - p.ref) * obs.g / p.cell
    z = sample(p.height, pix)
    geom = []
    for path in ps:
        dist = [Point(v).distance(obs.roof.boundary) * obs.g for v in path]
        radial = [np.linalg.norm(obs.rim - v, axis=1).min() * obs.g for v in path]
        geom.append([min(dist), max(dist), min(radial), max(radial)])
    out = [obs.matrix(ps), np.array(geom)]
    for radius in (0.45, 0.85, 1.35, 1.95):
        delta = n[:, None] * radius / p.cell
        a = (sample(p.height, pix + delta) - z) / radius
        b = (sample(p.height, pix - delta) - z) / radius
        lower = np.minimum(a, b)
        curvature = a + b
        out.extend(
            q[:, None]
            for q in (
                (lower > 0.075).mean(1),
                (curvature > 0.22).mean(1),
                np.quantile(lower, 0.28, axis=1),
                np.median(lower, axis=1),
                np.quantile(curvature, 0.25, axis=1),
            )
        )
    out.extend(
        q[:, None]
        for q in (
            np.abs(z[:, -1] - z[:, 0]) / np.maximum(0.3, length * obs.g * 0.84),
            np.std(np.diff(z, axis=1), axis=1),
            np.max(z, axis=1) - np.min(z, axis=1),
        )
    )
    return np.column_stack(out)


def agreement(paths, other, g):
    if not paths or not other:
        return np.zeros(len(paths))
    p, b = np.array(paths) * g, np.array(other) * g
    v = b[:, 1] - b[:, 0]
    lens = np.maximum(0.001, np.linalg.norm(v, axis=1))
    u = v / lens[:, None]
    pv = p[:, 1] - p[:, 0]
    punit = pv / np.maximum(np.linalg.norm(pv, axis=1)[:, None], 0.001)
    stations = p[:, :1] + np.linspace(0, 1, 25)[None, :, None] * pv[:, None]
    rel = stations[:, :, None] - b[None, None, :, 0]
    proj = np.einsum("nsbd,bd->nsb", rel, u)
    residual = rel - np.clip(proj, 0, lens)[..., None] * u
    ok = (np.linalg.norm(residual, axis=-1) < 0.45) & (abs(punit @ u.T)[:, None, :] > 0.98)
    return ok.any(-1).mean(1)


def changes(base, new, g):
    before = [q for q in base["lines"] if q["kind"] == "valley"]
    after = [q for q in new["lines"] if q["kind"] == "valley"]
    a, b = [q["points"] for q in before], [q["points"] for q in after]
    return [
        (source, q)
        for source, rows, rates in (
            ("lost", before, agreement(a, b, g)),
            ("new", after, agreement(b, a, g)),
        )
        for q, r in zip(rows, rates, strict=True)
        if r < 0.84
    ]


@lru_cache(maxsize=2)
def weights(sha):
    if sha != DIGEST(WEIGHTS):
        raise ValueError("Valley weights changed")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        return {k: f[k] for k in f}


def decision(observations, policy):
    keep = any(
        source == "lost" and score >= policy["protect"] for source, uid, score in observations
    )
    remove = {
        uid for source, uid, score in observations if source == "new" and score < policy["require"]
    }
    return keep, remove


def revise(im, roof, g, base, new, surface):
    card = registered()
    graph = new
    action = None
    if surface is not None and base["lines"] != new["lines"]:
        opts = changes(base, new, g)
        if opts:
            obs = Evidence(im, roof, g, surface)
            x = path_features(obs, [q["points"] for _, q in opts])
            if x is not None:
                scores = previous.estimates(x, weights(card["sha256"]["weights"]))[:, 0]
                keep, remove = decision(
                    [(src, q["id"], s) for (src, q), s in zip(opts, scores, strict=True)],
                    card["policy"],
                )
                if keep:
                    graph = base
                    action = "kept earlier valleys"
                elif remove:
                    ls = new["lines"]
                    hidden = [
                        {**q, "kind": "unclassified", "reviewReason": "weak valley height profile"}
                        for q in ls
                        if q["id"] in remove
                    ]
                    hidden = [*new.get("visibleSeams", []), *hidden]
                    graph = {
                        **new,
                        "lines": [q for q in ls if q["id"] not in remove],
                        "visibleSeams": hidden,
                        "faceAudit": {
                            **new.get("faceAudit", {}),
                            "uncertainBoundaries": len(hidden),
                        },
                    }
                    action = "withheld weak valleys"
    return {
        **graph,
        "version": VERSION,
        "checkpointSha256": DIGEST(CARD),
        "shapeValleyCheck": action,
        "fittedShape": None if action == "kept earlier valleys" else new.get("fittedShape"),
    }


def predict(im, roof, g, surface=None):
    base = previous.previous.predict(im, roof, g, surface)
    return revise(im, roof, g, base, previous.revise(im, roof, g, base, surface), surface)


def complete(im, roof, g, field, previous_graph, base, surface=None):
    earlier = previous.previous.complete(im, roof, g, field, previous_graph, base, surface)
    return revise(im, roof, g, earlier, previous.revise(im, roof, g, earlier, surface), surface)
