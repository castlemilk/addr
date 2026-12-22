"""Preserve the photographed ridge bearing and continuous crest through unbranched joints."""

import json

import numpy as np
from shapely.geometry import LineString, Point

from . import roof_offset_gable_steps as parent

base = parent.base
VERSION = "offset-gable-steps-v26.1"
REGISTRATION = parent.REGISTRATION.with_name(VERSION + ".json")


def balance(frame, edit, lines):
    if edit["added"] or len(edit["updated"]) != 2:
        return None
    old = [np.array(r["before"]["points"]) * frame.g for r in edit["updated"]]
    current = [np.array(lines[r["before"]["id"]]["points"]) * frame.g for r in edit["updated"]]
    edge = np.asarray(edit["edge"]) * frame.g
    indexes = [
        int(np.argmin(np.linalg.norm(p - tip, axis=1)))
        for p, tip in zip(current, edge, strict=True)
    ]
    losses = [parent.unit(a)[1] - parent.unit(b)[1] for a, b in zip(old, current, strict=True)]
    if max(losses) < 0.45 or min(losses) < -0.05:
        return None

    def crest(p):
        return base.probability(base.features(frame.xyz, p), frame.crest)

    current_scores = [crest(p) for p in current]
    if not all(crest(p) > v for p, v in zip(old, current_scores, strict=True)):
        return None
    u = min(frame.axes, key=lambda v: abs(v @ parent.unit(edge)[0]))
    best = None
    for shift in np.arange(-1.05, 1.051, 0.15):
        guide = edge + shift * u
        tips = [base.intersection(p, guide) for p in old]
        if any(q is None for q in tips):
            continue
        tips = np.asarray(tips)
        if max(np.linalg.norm(tips - edge, axis=1)) > 1.16 or base.contrast(frame, tips) < max(
            12, 0.36 * edit["nativeContrast"]
        ):
            continue
        if parent.step_stations(frame, tips, u) is None:
            continue
        edits = []
        for p, i, xy, score in zip(old, indexes, tips, current_scores, strict=True):
            q = p.copy()
            q[i] = xy
            if crest(q) < score or base.contrast(frame, q) < 0.88 * base.contrast(frame, p):
                break
            edits.append(q)
        if len(edits) != 2:
            continue
        loss = max(parent.unit(p)[1] - parent.unit(q)[1] for p, q in zip(old, edits, strict=True))
        if loss < max(losses) - 0.12 and (best is None or loss < best[0]):
            best = (loss, tips)
    if best:
        return [
            (row["before"]["id"], i, tip)
            for row, i, tip in zip(edit["updated"], indexes, best[1], strict=True)
        ]
    return None


def continuous(frame, whole, node):
    u, length = parent.unit(whole)
    fit = base.planes.fit(frame.xyz, whole)
    if (
        fit is None
        or fit.residual > 0.095
        or abs(fit.grade) > 0.085
        or min(fit.left, -fit.right) < 0.16
    ):
        return False
    # One common optical-to-laser offset must explain the entire ridge, including
    # both sides of the former shared vertex. A hip or crossing changes the grade.
    delta = fit.offset * parent.normal(u)
    for xy in [whole.mean(0), node - 1.75 * u, node + 1.75 * u]:
        p = xy + delta + np.array([[-1.55], [1.55]]) * u
        if base.probability(base.features(frame.xyz, p), frame.crest) < frame.crest["threshold"]:
            return False
    return length > 5 and base.contrast(frame, whole) >= 9


def merge(frame, edit, lines, apexes, frozen):
    if not edit["added"] or len(edit["updated"]) != 1:
        return None
    key = edit["updated"][0]["after"]["id"]
    if key in frozen:
        return None
    p = np.asarray(lines[key]["points"]) * frame.g
    tip = np.asarray(edit["edge"][edit["ridges"].index(key)]) * frame.g
    near = int(np.argmin(np.linalg.norm(p - tip, axis=1)))
    node = p[1 - near]
    incident = [
        r
        for r in lines.values()
        if r["id"] != key
        and LineString(np.asarray(r["points"]) * frame.g).distance(Point(node)) < 0.13
    ]
    if len(incident) != 1:
        return None
    other = incident[0]
    if (
        other["id"] in frozen
        or other["kind"] != "ridge"
        or other.get("source") not in base.MACHINE
        or other.get("checked")
        or other.get("humanEdited")
    ):
        return None
    q = np.asarray(other["points"]) * frame.g
    if min(np.linalg.norm(q - node, axis=1)) > 0.13:
        return None
    idx = int(np.argmin(np.linalg.norm(q - node, axis=1)))
    whole = np.array([q[1 - idx], p[near]])
    if (
        parent.unit(q[[1 - idx, idx]])[0] @ parent.unit(p[[1 - near, near]])[0] < 0.996
        or LineString(whole).distance(Point(node)) > 0.17
        or not frame.roof.buffer(0.01 / frame.g).covers(LineString(whole / frame.g))
    ):
        return None
    joints = [a for a in apexes if np.linalg.norm(np.asarray(a["point"]) * frame.g - node) <= 0.13]
    if any(
        a.get("checked") or a.get("humanEdited") or a.get("source") not in (None, *base.MACHINE)
        for a in joints
    ):
        return None
    if not continuous(frame, whole, node):
        return None
    return key, other["id"], whole if near == 1 else whole[::-1], joints


def layer(frame, src):
    if not src.get("offsetGableEdits"):
        return {**src, "gableCrestRefinements": []}
    lines = {r["id"]: r for r in src["lines"]}
    apexes = list(src["apexes"])
    joins = list(src["gableAbutments"])
    edits = []
    audit = []
    frozen = base.parent.weighted.pending(src) | {
        r["id"] for r in lines.values() if r.get("checked") or r.get("humanEdited")
    }
    frozen.update(
        row["after"]["id"] for old in src["endpointCompletionEdits"] for row in old["lines"]
    )
    for previous in src["offsetGableEdits"]:
        edit = previous
        ids = edit["ridges"]
        other_joins = {k for j in joins if j["ridges"] != ids for k in j["ridges"]}
        if not ((set(ids) & frozen) or (set(ids) & other_joins)):
            ends = balance(frame, edit, lines)
            if ends:
                adjusted = base.publish(frame, lines, apexes, dict(ends=ends, removed=[]))
                if adjusted is not None:
                    apexes = adjusted
                    edge = [lines[k]["points"][i] for k, i, _ in ends]
                    joins = [
                        {**j, "visibleJoinPoints": edge} if j["ridges"] == ids else j for j in joins
                    ]
                    audit.append(
                        dict(
                            method="retain_crest_bearings",
                            ridges=ids,
                            before=edit["edge"],
                            after=edge,
                        )
                    )
                    edit = {**edit, "edge": edge}
            connected = merge(frame, edit, lines, apexes, frozen | other_joins)
            if connected:
                key, other, whole, removed = connected
                audit.append(
                    dict(
                        method="continuous_crest", ridge=key, absorbed=lines[other], apexes=removed
                    )
                )
                lines[key] = {**lines[key], "points": (whole / frame.g).round(4).tolist()}
                del lines[other]
                apexes = [a for a in apexes if a not in removed]
        edit = {
            **edit,
            "updated": [{**r, "after": lines[r["after"]["id"]]} for r in edit["updated"]],
        }
        edits.append(edit)
    return {
        **src,
        "apexes": apexes,
        "lines": list(lines.values()),
        "gableAbutments": joins,
        "offsetGableEdits": edits,
        "gableCrestRefinements": audit,
    }


def apply(photo, roof, g, graph, xyz=None, original=None):
    digest = base.parent.weighted.file_hash
    card = json.loads(REGISTRATION.read_bytes())
    if (
        graph.get("version") != parent.VERSION
        or graph.get("checkpointSha256") != digest(parent.REGISTRATION)
        or card["parent"] != graph["checkpointSha256"]
        or card["code"] != digest(__file__)
    ):
        raise ValueError("Crest alignment requires the frozen offset gable model")
    if (
        xyz is not None
        and len(xyz)
        and original is not None
        and any(t.get("offsetGableEdits") for t in [graph, graph["reviewCrests"]])
    ):
        weights = parent.checkpoint(
            parent.REGISTRATION.read_bytes(),
            parent.WEIGHTS.read_bytes(),
            digest(parent.__file__),
            digest(parent.parent.REGISTRATION),
        )
        frame = parent.Frame(photo, roof, g, xyz, original, weights)
        result = {**layer(frame, graph), "reviewCrests": layer(frame, graph["reviewCrests"])}
    else:
        result = {
            **graph,
            "gableCrestRefinements": [],
            "reviewCrests": {**graph["reviewCrests"], "gableCrestRefinements": []},
        }
    return {**result, "version": VERSION, "checkpointSha256": digest(REGISTRATION)}
