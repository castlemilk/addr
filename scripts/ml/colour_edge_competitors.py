"""Test a valley against photographed crests and raised steps before changing a published drawing."""

import hashlib
from functools import cache

import numpy as np

from . import colour_edge_junctions as junctions
from . import wing_valley_spans as wings
from .roof_form_router import envelope_ok
from .roof_shape_model import estimates


@cache
def registered():
    card = junctions.registered()[0]
    path = junctions.MODEL.with_name(junctions.VERSION + "-competing-fold.npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != card["competingWeights"]:
        raise ValueError("Unexpected colour-edge competitor weights")
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def compare(paths, ctx, forest):
    if not len(paths):
        return []
    valley, crest, step, empty = estimates(ctx.describe(paths), forest).T
    # Both a real opposing fold and an unbroken surface challenge the valley interpretation.
    # The explicit competing fold is the stronger evidence. An ambiguous dark seam is weaker.
    return (np.maximum(np.maximum(crest, step), 0.68 * empty) * (1 - valley)).tolist()


def evidence(graph, before, proposal, outline, g, views, forest):
    ctx = junctions.Evidence(outline, g, views)
    base = junctions.branches(graph)
    prior = junctions.branches(before)
    recent = {k: q for k, q in prior.items() if k not in base}
    known = {c["line"] for c in before.get("confirmedWingCreases", {}).get("changes", [])}

    def marks(lines):
        paths = np.array([q["points"] for q in lines.values()]).reshape(-1, 2, 2) * g
        return dict(zip(lines, compare(paths, ctx, forest), strict=True))

    # Only recent automatic additions can be withdrawn by this check. A weak score on an
    # inherited branch has no authority to erase it.
    eligible = {k: q for k, q in recent.items() if k not in known and not wings.protected(q)}
    raw = marks(eligible)
    conflict = {}
    ring_form = graph.get("roofForm", {}).get("scores", {})
    for k, q in eligible.items():
        line = np.array(q["points"]) * g
        partners = [
            a
            for grp in proposal["offers"]
            for a in grp["fits"]
            if min(
                np.linalg.norm(np.array(a["path"]) - s, axis=1).max() for s in (line, line[::-1])
            )
            < 0.75
        ]
        witness = max((a["role"] for a in partners), default=0.0)
        geo = ctx.orient(line[None])[1][0]
        conflict[k] = dict(
            contradiction=raw[k],
            supported=witness,
            notchDistance=float(geo[2]),
            low=float(ring_form.get("low", 0)),
            step=bool(graph.get("terraceSteps")),
        )
    options = [a for group in proposal["offers"] for a in group["fits"]]
    scores = iter(compare(np.asarray([a["path"] for a in options]).reshape(-1, 2, 2), ctx, forest))
    groups = [
        {**gr, "fits": [{**a, "opposes": next(scores)} for a in gr["fits"]]}
        for gr in proposal["offers"]
    ]
    return dict(conflict=conflict, offers=groups)


def choose(plan, policy):
    cut, add, move = policy["opposes"], policy["admit"], policy["refit"]
    dropped = tuple(
        k
        for k, s in plan["conflict"].items()
        if s["contradiction"] >= cut
        and s["supported"] <= policy["support"]
        and (
            policy["topology"] == "all"
            or (s["step"] or s["low"] > 0.50)
            and policy["topology"] == "raised"
            or s["notchDistance"] > 0.90
            and policy["topology"] == "no inner corner"
        )
    )
    groups = []
    for entry in plan["offers"]:
        fits = [
            a
            for a in entry["fits"]
            if a["role"] >= min(add, move)
            and min(a["stops"]) >= policy["end"]
            and a["opposes"] <= policy["ceiling"]
        ]
        if fits:
            groups.append(fits)
    return dropped, sorted(groups, key=lambda fits: -max(a["role"] for a in fits))


def drop_recent(common, before, outline, g, dropped):
    if not dropped:
        return before
    base = junctions.branches(common)
    prior = junctions.branches(before)
    if set(dropped) == prior.keys() - base.keys():
        # Undo the trial additions and their face splits atomically; mirror every inherited
        # valley that the previous drawing kept or withheld before the additions.
        absent = {key: -1.0 for key in base.keys() - prior.keys()}
        clean = wings.draw(common, outline, g, [], absent, dict(add=0, pair=2, withdraw=0.5))
        if set(junctions.branches(clean)) != base.keys() & prior.keys():
            return before
        return clean
    return wings.draw(
        before, outline, g, [], {key: -1.0 for key in dropped}, dict(add=0, pair=2, withdraw=0.5)
    )


def draw(common, before, outline, g, plan, policy, sha):
    if policy.get("preservePrevious"):
        return before
    dropped, groups = choose(plan, policy)
    result = drop_recent(common, before, outline, g, dropped)
    changes = [
        dict(action="withdraw", line=k) for k in dropped if k not in junctions.branches(result)
    ]
    added = []
    for fits in groups:
        if len(added) == 2:
            break
        for a in fits:
            path = np.array(a["path"])
            if wings.pitches.same_branch(path, added).any():
                break
            target = a.get("refit")
            updated = (
                junctions.refit_existing(result, outline, g, target, path)
                if target and a["role"] >= policy["refit"]
                else None
            )
            if updated is not None:
                changes.append(dict(action="refit", line=target))
            else:
                if a["role"] < policy["admit"]:
                    continue
                offer = dict(
                    points=(path / g).tolist(),
                    score=a["role"],
                    pairScore=0,
                    mate=None,
                    junctionEvidence=True,
                )
                updated = wings.draw(
                    result, outline, g, [offer], {}, dict(add=0, pair=2, withdraw=0)
                )
                if updated is result:
                    updated = junctions.open_internal(result, outline, g, offer)
                if updated is None or updated is result:
                    continue
                changes.append(dict(action="add", line=updated["lines"][-1]["id"]))
            result = updated
            added.append(path)
            break
    if not changes or not envelope_ok(result, outline, g):
        return before
    result = dict(result)
    result.pop("wingValleySpans", None)
    result["colourEdgeJunctions"] = dict(
        version=junctions.VERSION, weightsSha256=sha, changes=changes
    )
    return result
