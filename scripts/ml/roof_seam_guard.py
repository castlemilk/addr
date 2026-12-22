"""Reject introduced duplicate spans in either direction on the final, rounded coordinates."""

import json
from itertools import combinations

import numpy as np

from . import roof_seam_valleys as parent

VERSION = "seam-valleys-v30.1"
REGISTRATION = parent.REGISTRATION.with_name(VERSION + ".json")
digest = parent.digest


def collides(a, b, g):
    p, q = np.array(a["points"]), np.array(b["points"])
    return parent.geometry.seams.conflict(p, [q], g) or parent.geometry.seams.conflict(q, [p], g)


def checked(layer, g):
    edits = layer.get("seamValleyEdits", [])
    if not edits:
        return {**layer, "seamConflictChecks": []}
    rows = {r["id"]: r for r in layer["lines"]}
    before = rows.copy()
    change_order = {}
    for i, edit in enumerate(edits):
        uid = edit["id"]
        if edit["method"] == "add":
            before.pop(uid, None)
        else:
            before[uid] = edit["before"]
        if edit["method"] != "withdraw":
            change_order[uid] = i
    rejected = []
    while change_order:
        for a, b in combinations(rows.values(), 2):
            candidates = [r["id"] for r in (a, b) if r["id"] in change_order]
            if not candidates or not collides(a, b, g):
                continue
            x, y = before.get(a["id"]), before.get(b["id"])
            if x and y and collides(x, y, g):
                continue
            # Roll back the later of two competing edits. Previously existing and
            # human-protected lines always have precedence over a new hypothesis.
            uid = max(candidates, key=change_order.__getitem__)
            rejected.append(
                dict(id=uid, other=b["id"] if uid == a["id"] else a["id"], candidate=rows[uid])
            )
            if uid in before:
                rows[uid] = before[uid]
            else:
                rows.pop(uid)
            change_order.pop(uid)
            break
        else:
            break
    blocked = {r["id"] for r in rejected}
    return {
        **layer,
        "lines": list(rows.values()),
        "seamValleyEdits": [e for e in edits if e["id"] not in blocked],
        "seamConflictChecks": rejected,
    }


def apply(graph, g):
    expected = dict(version=VERSION, parent=digest(parent.REGISTRATION), code=digest(__file__))
    if (
        json.loads(REGISTRATION.read_bytes()) != expected
        or graph.get("version") != parent.VERSION
        or graph.get("checkpointSha256") != expected["parent"]
    ):
        raise ValueError("Both-order valley check requires the registered seam model drawing")
    return {
        **checked(graph, g),
        "version": VERSION,
        "checkpointSha256": digest(REGISTRATION),
        "reviewCrests": checked(graph["reviewCrests"], g),
    }


def predict(photo, roof, g):
    return apply(parent.predict(photo, roof, g), g)
