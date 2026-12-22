"""Classify ambiguous shared face boundaries using a learned aerial map and the incident roof geometry."""

import numpy as np
from shapely.geometry import Point

from . import roof_fold_evidence as ev
from . import roof_fold_refinement as folds
from . import roof_shape_image as image
from .measured_valley_branches import sample

WEIGHTS = image.IMAGE.with_name("roof-shapes-v47-seams.npz")


def records(im, roof, g, graph, image_hash):
    if len(graph["roofFaces"]) < 2:
        return [], []
    options = ev.spans(graph, g)
    if not options:
        return [], []
    field = image.Field(im, roof, g, image_hash)
    obs = ev.Evidence(im, roof, g)
    geo = ev.edge_context(obs, graph, options)
    p = np.array([t[0] for t in options])
    d = p[:, 1] - p[:, 0]
    le = np.linalg.norm(d, axis=1).clip(1e-7)
    n = d[:, ::-1] * [-1, 1] / le[:, None]
    xy = p[:, :1] + np.linspace(0.07, 0.93, 17)[None, :, None] * d[:, None, :]
    pix = (xy - field.origin) / field.step
    off = n[:, None, :] * 0.75 / (g * field.step)
    features = [geo, np.tile(field.form, (len(p), 1))]
    for prob in field.maps:
        mid = sample(prob, pix)
        side = (sample(prob, pix + off) + sample(prob, pix - off)) / 2
        features.extend(
            x[:, None]
            for x in (
                mid.mean(1),
                np.quantile(mid, 0.2, axis=1),
                mid.max(1),
                (mid - side).mean(1),
                mid[:, 1:5].mean(1),
                mid[:, -5:-1].mean(1),
            )
        )
    facial = []
    for path, *_ in options:
        adjacent = [roof.boundary.distance(Point(q)) * g for q in path]
        endpoints = np.linalg.norm(p[:, :, None, :] - path[None, None, :, :], axis=-1) * g
        incident = (np.min(endpoints, axis=1) < 0.20).sum(axis=0) - 1
        facial.append([min(adjacent), max(adjacent), min(incident), max(incident)])
    features.append(facial)
    out = []
    for j, (path, a, b, prior) in enumerate(options):
        q = prior or dict(
            id=f"roof-shape-seam-{a + 1}-{b + 1}-{j + 1}",
            points=path.round(6).tolist(),
            faces=[graph["roofFaces"][a]["id"], graph["roofFaces"][b]["id"]],
            source="aerial fold map",
        )
        out.append(q)
    return out, np.column_stack(features)


def possibilities(records, predictions):
    result = []
    for q, s in zip(records, predictions, strict=True):
        old = q.get("kind")
        k = int(np.argmax(s[:3]))
        family = ev.KINDS[k]
        if old != family:
            action = "add" if old is None else "change"
            # An existing stroke can be correctly placed but have the wrong role.
            # For relabelling, compare the pitched roles conditional on a fold.
            denom = 0.10 + s[:3].sum() if old else 1.0
            confidence = float(s[k] / denom)
            margin = float((s[k] - np.delete(s[:3], k).max()) / denom)
            result.append(
                (
                    action + "-" + family,
                    confidence,
                    margin,
                    (action, confidence, 1.0, {**q, "kind": family}),
                )
            )
        if old is not None:
            result.append(
                (
                    "drop-" + old,
                    float(s[3]),
                    float(s[3] - s[:3].max()),
                    ("drop", float(s[3]), 1.0, q),
                )
            )
    return result


def apply(graph, offers, policy):
    chosen = [
        record
        for key, s, m, record in offers
        if key in policy and policy[key] is not None and s >= policy[key][0] and m >= policy[key][1]
    ]
    relabelled = {q["id"] for action, _, _, q in chosen if action == "change"}
    chosen = [v for v in chosen if v[0] != "drop" or v[3]["id"] not in relabelled]
    if not chosen:
        return graph
    revised, _, _ = folds.assign_roles(
        graph, chosen, dict(add=0.0, change=0.0, drop=0.0, margin=0.0)
    )
    return revised
