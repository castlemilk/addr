"""Keep an established valley unless its image and faces both strongly contradict it."""

import json
from functools import lru_cache

import numpy as np

from . import roof_bend_valleys as trial

VERSION = "roof-bends-valleys-v42.1"
CARD = trial.CARD.with_name(VERSION + ".json")
DIGEST = trial.DIGEST
# The scene cache supplies exactly these two authenticated predecessors.
parent = trial.parent


def identity():
    return dict(engine=DIGEST(__file__), verifier=DIGEST(trial.CARD))


@lru_cache(maxsize=2)
def _load(raw, signature):
    card = json.loads(raw)
    if card["version"] != VERSION or card["sha256"] != dict(signature):
        raise ValueError("Valley guard registration mismatch")
    return card["policy"]


def registered():
    trial.registered()
    return _load(CARD.read_bytes(), tuple(identity().items()))


def held_before(p, older, g):
    if parent.aligned(p, older, g) >= 0.68:
        return True
    for other in older:
        cos, share, back, dist = parent.joins.rails(p, other, g)
        if cos >= 0.985 and min(share, back) >= 0.52 and dist <= 0.40:
            return True
    return False


def complete(im, roof, g, field, previous, base):
    policy = registered()
    refined = trial.complete(im, roof, g, field, previous, base)
    demoted = set(refined["valleysDemoted"])
    keep = set()
    old = parent.points(base, "valley")
    rejected = {q["id"]: q for q in refined.get("visibleSeams", []) if q["id"] in demoted}
    in_scale = policy["gsdRange"][0] <= g <= policy["gsdRange"][1]
    for line in previous["lines"]:
        ident = line["id"]
        if ident not in demoted or not held_before(np.array(line["points"]), old, g):
            continue
        decision = rejected[ident]
        if (
            not in_scale
            or decision["valleyProbability"] >= policy["nativeFloor"]
            or decision["surfaceSupport"] >= policy["surfaceFloor"]
        ):
            keep.add(ident)
    if keep:
        # Preserve the v41 ordering and the v42 pair at a split ridge position.
        by_id = {q["id"]: q for q in refined["lines"]}
        bends = {b["line"] for b in refined["ridgeBends"]}
        lines = []
        for line in previous["lines"]:
            ident = line["id"]
            if ident in bends:
                lines.extend(by_id[ident + suffix] for suffix in ("-bend-1", "-bend-2"))
            elif ident in keep:
                lines.append(line)
            elif ident in by_id:
                lines.append(by_id[ident])
        seams = [q for q in refined.get("visibleSeams", []) if q["id"] not in keep]
        refined = {
            **refined,
            "lines": lines,
            "visibleSeams": seams,
            "valleysDemoted": [q for q in refined["valleysDemoted"] if q not in keep],
            "faceAudit": {**refined["faceAudit"], "uncertainBoundaries": len(seams)},
        }
    return {
        **refined,
        "version": VERSION,
        "checkpointSha256": DIGEST(CARD),
        "deferredValleys": len(refined["valleysDemoted"]),
        "status": "ridge bends with protected established valleys",
    }


def predict(im, roof, g):
    joint = parent.parent
    field = joint.plane.field_model.infer(im, roof, g)
    optical = joint.joins.aerial.predict(im, roof, g)
    planes = joint.plane.predict(im, roof, g, field=field)
    roles = joint.parent.parent.parent.classify(
        joint.joins.choose(im, roof, g, optical, planes, field), roof, g, field
    )
    early = joint.parent_drawing(im, roof, g, field, optical, roles)
    base = joint.complete(im, roof, g, field, early, optical)
    return complete(im, roof, g, field, parent.complete(im, roof, g, field, base, early), base)
