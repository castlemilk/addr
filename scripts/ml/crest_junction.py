"""Preserve a connected hip or valley junction when an inferred ridge would run past it."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from shapely.geometry import Point

from . import crest_tip as tip

OUT = tip.whole.MODEL / "junction"


def contacts(frame, lines, slot, end):
    ridge = tip.geom.base.path(lines[slot]) * frame.g
    point = ridge[end]
    u = point - ridge[1 - end]
    size = np.linalg.norm(u)
    if size < 0.8:
        return []
    u /= size
    out = []
    for j, line in enumerate(lines):
        if line["kind"] not in ("hip", "valley") or len(line["points"]) != 2:
            continue
        p = tip.geom.base.path(line) * frame.g
        ix = int(np.argmin(np.linalg.norm(p - point, axis=1)))
        side = p[1 - ix] - p[ix]
        length = np.linalg.norm(side)
        if length < 1.2:
            continue
        v = side / length
        angle = v @ u
        offset = p[ix] - point
        along = float(offset @ u)
        # A hip that already lands on the last two pixels of the existing ridge
        # is connected. Use the distance to that terminal segment in the image.
        gap = np.linalg.norm(offset - np.clip(along, -2 * frame.g, 0) * u)
        if gap > 1.1 or angle < 0.04 or angle > 0.91:
            continue
        far = frame.roof.boundary.distance(Point(p[1 - ix]))
        near = frame.roof.boundary.distance(Point(point))
        if far > 0.95 and far > 0.6 * near:
            continue
        # Only an attached sloping branch directed outward towards its eave can anchor this stop.
        out.append(
            dict(
                slot=j,
                gapM=float(gap),
                orientation=float(angle),
                side=int(np.sign(tip.geom.cross(u, v))),
                kind=line["kind"],
                rimGapM=far,
                lengthM=length,
            )
        )
    return out


def supported(contacts, photo_scale, rule):
    if not contacts:
        return False
    cutoff = max(rule["metres"], rule["pixels"] * photo_scale)
    return any(v["gapM"] <= cutoff for v in contacts)


@lru_cache(maxsize=1)
def policy():
    card = json.loads((OUT / "junctions.json").read_bytes())
    if card["engine"] != tip.whole.sha(Path(__file__)) or card["tips"] != tip.whole.sha(
        tip.OUT / "selection.json"
    ):
        raise ValueError("Junction decision changed")
    return card["rule"]


def protect(frame, lines, g, pred, rule):
    drawn, edits, mapping = pred
    removed = {e["inputSlot"] for e in edits if e["action"] == "duplicate"}
    out = list(drawn)
    keep = []
    guarded = {}
    for e in edits:
        i = e["inputSlot"]
        end = e.get("end")
        linked = []
        if e["action"] == "place-end" and e["signedMoveM"] > 0.45 and i not in removed:
            linked = contacts(frame, lines, i, end)
        if not supported(linked, g, rule):
            keep.append(e)
            continue
        guarded[i, end] = linked
        keep.append(
            dict(
                inputSlot=i,
                end=end,
                action="keep-junction",
                tip=lines[i]["points"][end],
                rejectedTip=e["tip"],
                outwardBranches=linked,
            )
        )
    for i in sorted({j for j, _ in guarded}):
        outslot = mapping[i]
        line = out[outslot]
        points = list(line["points"])
        ends = {e for j, e in guarded if j == i}
        for end in ends:
            points[end] = lines[i]["points"][end]
        if points == lines[i]["points"]:
            out[outslot] = lines[i]
            continue
        updated = dict(line, points=points)
        record = dict(updated["crestTipReview"])
        record["moves"] = [q for q in record["moves"] if q["end"] not in ends]
        updated["crestTipReview"] = record
        previous = [q for q in lines[i].get("inferredEnds", []) if q["end"] in ends]
        if previous:
            updated["inferredEnds"] = updated.get("inferredEnds", []) + previous
        out[outslot] = updated
    return out, keep, mapping


def trace(image, shell, g, lines):
    pred = tip.trace(image, shell, g, lines)
    if not any(e["action"] == "place-end" for e in pred[1]):
        return pred
    return protect(tip.geom.Frame(image, shell, g), lines, g, pred, policy())
