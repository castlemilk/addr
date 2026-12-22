"""Select photographed hipped-roof junctions as a connected alternative to isolated folds."""

import json
from functools import lru_cache

import numpy as np

from . import roof_continuous_valleys as previous
from . import roof_face_edge_completion as face_edges
from . import roof_hipped_surface as geometry
from .valley_branches import tree_scores

VERSION = "roof-junction-completion-v45"
CARD = previous.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
DIGEST = previous.DIGEST
parent = previous.parent
KINDS = geometry.KINDS


def identity():
    return dict(
        engine=DIGEST(__file__),
        geometry=DIGEST(geometry.__file__),
        faceEdges=DIGEST(face_edges.__file__),
        skeleton=DIGEST(geometry.valley_branches.__file__),
        profile=DIGEST(previous.previous.shape.sections.__file__),
        weights=DIGEST(WEIGHTS),
        previous=DIGEST(previous.CARD),
    )


@lru_cache(maxsize=1)
def _check(raw, hashes):
    record = json.loads(raw)
    if record["sha256"] != dict(hashes) or record["version"] != VERSION:
        raise ValueError("Hipped junction model registration changed")
    with np.load(WEIGHTS, allow_pickle=False) as arr:
        heads = {
            mode: {k[len(mode) + 1 :]: arr[k] for k in arr if k.startswith(mode + "_")}
            for mode in ("aerial", "measured", "edgesaerial", "edgesmeasured")
        }
    return record["rules"], heads


def registered():
    previous.registered()
    return _check(CARD.read_bytes(), tuple(identity().items()))


def proximity(points, alternatives, g):
    """Share of native stations near an aligned crease, allowing different segmentation."""
    if not len(points) or not len(alternatives):
        return np.zeros(len(points))
    a = np.asarray(points) * g
    b = np.asarray(alternatives) * g
    delta = b[:, 1] - b[:, 0]
    length = np.linalg.norm(delta, axis=1)
    along = delta / np.maximum(length[:, None], 1e-8)
    axis = a[:, 1] - a[:, 0]
    axis = axis / np.maximum(np.linalg.norm(axis, axis=1)[:, None], 1e-8)
    t = np.linspace(0.05, 0.95, 11)[None, :, None]
    xy = a[:, :1] + t * (a[:, 1:] - a[:, :1])
    v = xy[:, :, None, :] - b[:, 0]
    s = np.einsum("ijkl,kl->ijk", v, along)
    perp = abs(np.einsum("ijkl,kl->ijk", v, along[:, ::-1] * [-1, 1]))
    return (
        (
            (perp <= 0.82)
            & (s >= -0.24)
            & (s <= length + 0.24)
            & (abs(axis @ along.T)[:, None, :] >= 0.948)
        )
        .any(2)
        .mean(1)
    )


def describe(candidate, base, g):
    layout, xy, graph, rgb, height, slope = candidate
    kept = graph["lines"]
    prior = base["lines"]
    points = np.array([q["points"] for q in kept])
    old = np.array([q["points"] for q in prior]).reshape(-1, 2, 2)
    types = np.array([KINDS.index(q["kind"]) for q in kept])
    previous_types = np.array([q["kind"] for q in prior])
    length = np.linalg.norm(points[:, 1] - points[:, 0], axis=1) * g
    old_length = np.linalg.norm(old[:, 1] - old[:, 0], axis=1) * g
    previous_support = np.zeros(len(old))
    present = np.zeros(len(points))
    for i, kind in enumerate(KINDS):
        o = previous_types == kind
        k = types == i
        present[k] = proximity(points[k], old[o], g)
        previous_support[o] = proximity(old[o], points[k], g)
    moved = np.linalg.norm(xy - layout.xy, axis=1) * g
    local = np.column_stack(
        [np.eye(3)[types], np.log1p(length), rgb, present, moved[layout.edges].max(1)]
    )
    hipped_rim = len(layout.rings)
    coverage = (
        np.average(previous_support, weights=np.maximum(old_length, 0.1)) if len(old) else 0.0
    )
    general = [
        np.log1p(hipped_rim),
        np.log1p(length.sum()),
        coverage,
        np.mean(present),
        *rgb.mean(0),
        np.mean(rgb[:, 1] > 0.38),
        sum((types == 1) & (present >= 0.65)),
    ]
    native = np.column_stack([local, np.broadcast_to(general, (len(local), len(general)))])
    measured = (
        None
        if height is None
        else np.column_stack(
            [native, height, np.broadcast_to(np.median(np.abs(height), axis=0), height.shape)]
        )
    )
    angles = (points[:, 1] - points[:, 0]) * g / length[:, None]
    if measured is not None:
        measured = np.column_stack((measured, np.full(len(points), slope)))
    return dict(
        angles=angles,
        slope=slope,
        edges=layout.edges,
        outer=len(layout.rim),
        native=native,
        measured=measured,
        present=present,
        incumbent=float(coverage),
        lengths=length,
        types=types,
        optical=rgb,
        oldLength=old_length,
        oldSupport=previous_support,
    )


def selection(info, scores, rule):
    types, length = info["types"], info["lengths"]
    observed = info["present"]
    opt = info["optical"]
    long = length >= 1.0
    if not long.any():
        return None
    score = np.clip(scores, 0, 1)
    existing = observed >= 0.65
    actual = long & (existing | ((opt[:, 0] >= 0.67) & (opt[:, 2] >= 0.55)))
    # Two independent eave diagonals and a crest are strong evidence for hipped ends.
    anchors = (types == 1) & existing & long & (score >= rule["anchor"])
    bearings = info["angles"][anchors]
    photographed_fan = (
        (len(bearings) >= 2 and np.any(np.abs(bearings @ bearings.T) < 0.65))
        and np.any((types == 0) & existing & long)
        and info["incumbent"] >= 0.80
        and sum(long & ~existing & actual) >= 2
        and np.average(actual[long], weights=length[long]) >= 0.79
    )
    majority = np.average(score[long], weights=np.minimum(length[long], 6))
    trusted = info["oldLength"] >= 2.6
    if np.any(trusted & (info["oldSupport"] < 0.30)) or info["incumbent"] < rule["backbone"]:
        return None
    if info["slope"] is not None and float(info["slope"]) < 0.62:
        return None
    if not photographed_fan and majority < rule["layout"]:
        return None
    keep = existing | (score >= rule["line"])
    if photographed_fan:
        keep |= (opt[:, 0] >= 0.50) & (opt[:, 2] >= 0.40) & (opt[:, 6] > -0.10)
        # An eave end cap has a ridge entering between two hips. A weaker partner
        # still needs its own contrast along at least a third of the photographed diagonal.
        for j in np.flatnonzero(~keep & (types == 1) & (opt[:, 0] >= 0.50) & (opt[:, 2] >= 0.30)):
            a, b = info["edges"][j]
            if min(a, b) >= info["outer"]:
                continue
            neighbours = keep & np.any(info["edges"] == max(a, b), axis=1)
            if np.any(neighbours & (types == 0)) and np.any(neighbours & (types == 1)):
                keep[j] = True
    if not np.any(keep & ~existing & long):
        return None
    return keep


def connected(keep, e, lengths):
    selected = keep.copy()
    # Short real links inherit the junction only when supported folds enter at both ends.
    for j in np.flatnonzero(~keep & (lengths < 1.25)):
        a, b = e[j]
        if sum(keep & np.any(e == a, axis=1)) >= 2 and sum(keep & np.any(e == b, axis=1)) >= 2:
            selected[j] = True
    return selected


def materialize(candidate, base, info, keep, g):
    layout, xy, graph = candidate[:3]
    e = layout.edges
    selected = connected(keep, e, info["lengths"])
    lines = [q for q, k in zip(graph["lines"], selected, strict=True) if k]
    seams = [
        {**q, "kind": "unclassified", "reviewReason": "pitched crease has weak image support"}
        for q, k in zip(graph["lines"], selected, strict=True)
        if not k
    ]
    peaks = []
    for i in range(len(layout.rings), len(xy)):
        ids = np.flatnonzero(selected & np.any(e == i, axis=1))
        if len(ids) < 2 or not any(layout.kinds[j] == "ridge" for j in ids):
            continue
        others = np.array([b if a == i else a for a, b in e[ids]])
        if np.max(layout.arrival[others]) <= layout.arrival[i] + 0.12:
            peaks.append(dict(id=f"pitch-apex-{i}", point=xy[i].round(6).tolist(), score=1.0))
    return {
        **base,
        **graph,
        "lines": lines,
        "apexes": peaks,
        "visibleSeams": seams,
        "faceAudit": {"uncertainBoundaries": len(seams), "openFolds": 0, "status": "segmented"},
        "wingRepair": [],
        "gableJunctions": [],
        "valleyContinuity": {"joinedRuns": 0, "outletChanges": []},
        "valleyChanges": [],
        "valleyLengthChanges": [],
        "deferredValleys": sum(
            not k and role == "valley" for k, role in zip(selected, layout.kinds, strict=True)
        ),
        "jointLayout": "image_fitted_hips",
        "layout": "image-fitted hipped roof",
    }


def revise(im, roof, g, base, surface=None):
    rules, heads = registered()
    trial = geometry.candidate(im, roof, g, surface)
    drawn = base
    if trial is not None:
        evidence = describe(trial, base, g)
        mode = "aerial" if evidence["measured"] is None else "measured"
        x = evidence["native"] if mode == "aerial" else evidence["measured"]
        keep = selection(evidence, tree_scores(x, heads[mode]), rules[mode])
        if keep is not None:
            drawn = materialize(trial, base, evidence, keep, g)
    if drawn is base and trial is not None and heads["edges" + mode] and rules[mode]["edge"] <= 1:
        choices = face_edges.proposals(im, roof, g, base, surface, trial, proximity)
        if choices:
            scores = tree_scores(np.array([v for _, v in choices]), heads["edges" + mode])
            selected = [
                q for (q, _), s in zip(choices, scores, strict=True) if s >= rules[mode]["edge"]
            ]
            drawn = face_edges.extend(base, selected, g)
    return {
        **drawn,
        "version": VERSION,
        "checkpointSha256": DIGEST(CARD),
        "status": "connected roof junctions",
        "junctionCompletion": drawn is not base,
        "junctionMethod": (
            "retained"
            if drawn is base
            else "existing face edges"
            if drawn.get("completedFaceEdges")
            else "hipped surface"
        ),
    }


def complete(im, roof, g, field, previous_graph, base, surface=None):
    return revise(
        im, roof, g, previous.complete(im, roof, g, field, previous_graph, base, surface), surface
    )


def predict(im, roof, g, surface=None):
    return revise(im, roof, g, previous.predict(im, roof, g, surface), surface)
