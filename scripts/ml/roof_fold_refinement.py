"""Refine shared fold junctions and upper eaves from the original image and optional height survey."""

import json
from functools import lru_cache

import numpy as np

from . import roof_fold_alignment as geometry
from . import roof_fold_evidence as evidence
from . import roof_fold_pairs as pairs
from . import roof_gable_ridge_fit as gables
from . import roof_hipped_ridge_alignment as caps
from . import roof_junction_completion as previous

VERSION = "roof-fold-refinement-v46"
CARD = previous.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
GABLE_WEIGHTS = CARD.with_name(VERSION + "-gables.npz")
PAIR_WEIGHTS = CARD.with_name(VERSION + "-pairs.npz")
DIGEST = previous.DIGEST
parent = previous.parent
KINDS = evidence.KINDS


def signature():
    return dict(
        engine=DIGEST(__file__),
        geometry=DIGEST(geometry.__file__),
        features=DIGEST(evidence.__file__),
        caps=DIGEST(caps.__file__),
        gableGeometry=DIGEST(gables.__file__),
        gableWeights=DIGEST(GABLE_WEIGHTS),
        duplicateGeometry=DIGEST(pairs.__file__),
        pairWeights=DIGEST(PAIR_WEIGHTS),
        predecessor=DIGEST(previous.CARD),
        weights=DIGEST(WEIGHTS),
    )


@lru_cache(maxsize=2)
def load_heads(weight_hash):
    if weight_hash != DIGEST(WEIGHTS):
        raise ValueError("Fold weights changed")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        return {
            k: {n[len(k) + 1 :]: f[n] for n in f if n.startswith(k + "_")}
            for k in ("foldaerial", "foldmeasured", "roleaerial", "rolemeasured", "eave")
        }


@lru_cache(maxsize=2)
def gable_heads(weight_hash):
    if weight_hash != DIGEST(GABLE_WEIGHTS):
        raise ValueError("Gable weights changed")
    with np.load(GABLE_WEIGHTS, allow_pickle=False) as f:
        return {
            k: {n[len(k) + 1 :]: f[n] for n in f if n.startswith(k + "_")}
            for k in ("aerial", "measured")
        }


@lru_cache(maxsize=2)
def pair_heads(weight_hash):
    if weight_hash != DIGEST(PAIR_WEIGHTS):
        raise ValueError("Pair weights changed")
    with np.load(PAIR_WEIGHTS, allow_pickle=False) as f:
        return {
            k: {n[len(k) + 1 :]: f[n] for n in f if n.startswith(k + "_")}
            for k in ("aerial", "measured")
        }


def registered():
    previous.registered()
    card = json.loads(CARD.read_bytes())
    if card["version"] != VERSION or card["sha256"] != signature():
        raise ValueError("Fold refinement registration changed")
    return card["rules"], load_heads(card["sha256"]["weights"])


def inputs(im, roof, g, surface, heads):
    obs = evidence.Evidence(im, roof, g, surface)
    mode = "aerial" if obs.profile.height is None else "measured"
    return obs, mode, dict(fold=heads["fold" + mode], role=heads["role" + mode], eave=heads["eave"])


def role_offers(obs, graph, head):
    options = evidence.spans(graph, obs.g)
    if not options:
        return []
    scores = evidence.evaluate_head(evidence.edge_context(obs, graph, options), head).clip(0, 1)
    out = []
    uncertain = any(q is None for _, _, _, q in options) or len(graph["lines"]) <= 2
    for (p, i, j, q), s in zip(options, scores, strict=True):
        order = np.argsort(-s, kind="stable")
        k = int(order[0])
        if (
            uncertain
            and q is not None
            and s[k] < 0.34
            and np.linalg.norm(p[1] - p[0]) * obs.g >= 1.0
        ):
            out.append(("drop", float(1 - s[k]), 1.0, q))
        if q is not None and q["kind"] == KINDS[k]:
            continue
        change = "change" if q is not None else "add"
        record = (
            {**q, "kind": KINDS[k]}
            if q is not None
            else dict(
                id=f"face-fold-{i + 1}-{j + 1}-{len(out) + 1}",
                points=p.round(6).tolist(),
                kind=KINDS[k],
                faces=[graph["roofFaces"][i]["id"], graph["roofFaces"][j]["id"]],
                source="fitted seam role",
            )
        )
        out.append((change, float(s[k]), float(s[k] - s[order[1]]), record))
    return out


def assign_roles(graph, offers, rule):
    new = []
    changed = {}
    inactive = {}
    protected = set()
    for action, score, margin, q in offers:
        if score < rule.get(action, 2.0) or margin < rule["margin"]:
            continue
        if action in ("drop", "pair"):
            if action == "pair":
                protected.add(q["pairedWith"])
            inactive[q["id"]] = {
                **q,
                "kind": "unclassified",
                "reviewReason": "weak surveyed fold signature",
            }
        elif action == "change":
            changed[q["id"]] = q
        else:
            new.append(q)
    for uid in set(changed) | protected:
        inactive.pop(uid, None)
    if not changed and not new and not inactive:
        return graph, 0, 0
    lines = [changed.get(q["id"], q) for q in graph["lines"] if q["id"] not in inactive] + new
    paths = {tuple(sorted(tuple(np.round(e, 3)) for e in q["points"])) for q in new}
    seams = [
        s
        for s in graph.get("visibleSeams", [])
        if tuple(sorted(tuple(np.round(e, 3)) for e in s["points"])) not in paths
    ]
    active_ridge = {geometry.key(p) for q in lines if q["kind"] == "ridge" for p in q["points"]}
    lost = {
        geometry.key(p)
        for q in graph["lines"]
        if q["kind"] == "ridge" and (q["id"] in inactive or q["id"] in changed)
        for p in q["points"]
    }
    peaks = [a for a in graph["apexes"] if geometry.key(a["point"]) not in lost - active_ridge]
    return (
        {
            **graph,
            "lines": lines,
            "apexes": peaks,
            "visibleSeams": [*seams, *inactive.values()],
            "withheldFolds": list(inactive),
        },
        len(new),
        len(changed),
    )


def cap_align(base, obs, head, cut):
    moves = {}
    for gain, part in caps.proposals(obs, base, head):
        if gain >= cut and not moves.keys() & part.keys():
            moves.update(part)
    graph = geometry.shift_graph(base, obs.roof, obs.g, moves)
    return graph, len(moves) // 2 if graph is not base else 0


def revise(im, roof, g, base, surface=None):
    rules, weights = registered()
    obs, mode, heads = inputs(im, roof, g, surface, weights)
    rule = rules[mode]
    graph, n, m = geometry.align(base, obs, heads, rule)
    graph, ncaps = cap_align(graph, obs, heads["fold"], rule["cap"])
    offer = gables.offer(obs, graph, heads["fold"], gable_heads(DIGEST(GABLE_WEIGHTS))[mode])
    gable = False
    if offer is not None and offer[0] >= rule["gable"]:
        fitted = gables.draw(graph, roof, g, offer[1])
        gable = fitted is not graph
        graph = fitted
    if gable:
        a, c = 0, 0
    else:
        opts = role_offers(obs, graph, heads["role"]) + pairs.offers(
            obs, graph, heads["fold"], pair_heads(DIGEST(PAIR_WEIGHTS))[mode]
        )
        graph, a, c = assign_roles(graph, opts, rule)
    return {
        **graph,
        "version": VERSION,
        "checkpointSha256": DIGEST(CARD),
        "foldRefinement": {
            "junctions": n,
            "upperEaves": m,
            "caps": ncaps,
            "gable": int(gable),
            "newFolds": a,
            "newRoles": c,
            "withheld": len(graph.get("withheldFolds", [])),
        },
        "status": "refined roof folds",
        "faceAudit": {
            **graph.get("faceAudit", {}),
            "uncertainBoundaries": len(graph.get("visibleSeams", [])),
        },
    }


def predict(im, roof, g, surface=None):
    return revise(im, roof, g, previous.predict(im, roof, g, surface), surface)


def complete(im, roof, g, field, previous_graph, base, surface=None):
    return revise(
        im, roof, g, previous.complete(im, roof, g, field, previous_graph, base, surface), surface
    )
