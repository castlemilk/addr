"""Retain a photographed earlier wing when two endpoint fits independently select its crease."""

import numpy as np
from shapely.affinity import scale

from . import wing_crease_agreement as agreement
from . import wing_crease_fit as fit
from . import wing_valley_spans as wing


def offers(graph, previous, roof, g, views):
    """Only existing trial valleys omitted by the stricter admission check are reconsidered."""
    candidates = [
        q
        for q in previous
        if q.get("source") == "aerial wing valley"
        and not q.get("faces")
        and not q.get("faceSpans")
        and not wing.protected(q)
    ]
    if not candidates:
        return []
    existing = [np.asarray(q["points"])[[0, -1]] * g for q in graph["lines"]]
    shape = scale(roof, xfact=g, yfact=g, origin=(0, 0))
    readers = [fit.frame(v) for v in views]
    card, forest = fit.registered()
    rule = card.get("agreement")
    if not rule:
        return []
    result = []
    for q in candidates:
        seed = np.asarray(q["points"]) * g
        if wing.pitches.same_branch(seed, existing).any():
            continue
        paths, x = fit.alternatives(seed, readers, shape)
        if not len(paths) or not np.allclose(paths[0], seed):
            continue
        _, scores = fit.choose(paths, x, forest)
        e = agreement.evidence(paths, x, scores)
        # This admission path requires both fits to agree even when the role model is confident.
        k = agreement.decide(e, scores, np.inf, rule)
        if not k:
            continue
        nodes = np.asarray(existing).reshape(-1, 2)
        if (
            len(nodes)
            and (
                (np.linalg.norm(seed[:, None] - nodes, axis=2) < 0.18)
                & (np.linalg.norm(paths[k, :, None] - nodes, axis=2) > 0.25)
            ).any()
        ):
            continue
        result.append(
            dict(
                points=(paths[k] / g).tolist(),
                score=float(q.get("score", 0)),
                mate=None,
                pairScore=0,
                junctionEvidence=True,
                parent=q["id"],
            )
        )
    return result


def apply(graph, base, previous, roof, g, views, enabled):
    if not enabled:
        return graph
    room = 3 - sum(
        q["kind"] == "valley" and q["id"] not in {b["id"] for b in base["lines"]}
        for q in graph["lines"]
    )
    result = graph
    changes = []
    for offer in offers(graph, previous, roof, g, views):
        if len(changes) >= room:
            break
        updated = wing.draw(result, roof, g, [offer], {}, dict(add=0, pair=2, withdraw=0))
        if updated is result:
            continue
        result = dict(updated)
        audit = result.pop("wingValleySpans")
        changes.extend(
            dict(line=c["line"], parent=offer["parent"])
            for c in audit["changes"]
            if c["action"] == "add"
        )
    if not changes:
        return graph
    return {
        **result,
        "confirmedWingCreases": {"changes": changes, "weights": fit.registered()[0]["weights"]},
    }
