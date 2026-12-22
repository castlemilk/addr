"""Check folds that enter the roof drawing only after the outer eave is refitted."""

import numpy as np

from .experiments.roof_benchmark.reviews import line_match_pairs

VERSION = "stepped-eaves-v2.1"


def accepted(previous, proposed, scores, g):
    """A new valley needs optical valley evidence or an independent geometric match."""
    ref = [(np.asarray(line) * g).tolist() for line in previous]
    paths = [(np.asarray(line) * g).tolist() for line in proposed]
    keep = {b for _, b in line_match_pairs(ref, paths)}
    for i, (p, (step, valley)) in enumerate(zip(proposed, scores, strict=True)):
        if len(p) != 2 or (valley >= 0.5 and valley > step):
            keep.add(i)
    return keep


def apply(original, revised, scores, g):
    old = [q["points"] for q in original["lines"] if q["kind"] == "valley"]
    lines = [q for q in revised["lines"] if q["kind"] == "valley"]
    keep = accepted(old, [q["points"] for q in lines], scores, g)
    unchecked = {line["id"] for i, line in enumerate(lines) if i not in keep}
    if not unchecked:
        return revised
    seams = [
        {
            **q,
            "kind": "unclassified",
            "possibleKind": "valley",
            "reviewReason": "This valley appears only after the eave moves. Check the draining planes on the aerial.",
            "stepAssessment": "depends on revised eave",
        }
        for q in lines
        if q["id"] in unchecked
    ]
    audit = dict(revised.get("faceAudit", {}))
    audit.update(
        status="needs review", uncertainBoundaries=audit.get("uncertainBoundaries", 0) + len(seams)
    )
    return {
        **revised,
        "lines": [q for q in revised["lines"] if q["id"] not in unchecked],
        "visibleSeams": [*revised.get("visibleSeams", []), *seams],
        "faceAudit": audit,
        "eaveDependentValleys": sorted(unchecked),
    }
