"""Apply the frozen crest geometry to proposals and preserve later annotation edits."""

from . import roof_crest_span_geometry as solver

VERSION = solver.VERSION
REGISTRATION = solver.REGISTRATION
parent = solver.parent
release = solver.release


def eligible_history(tier):
    lines = {r["id"]: r for r in tier["lines"]}
    return [
        e
        for e in tier.get("pointPlaneEdits", [])
        if e["method"] != "remove_parallel"
        or (
            e["kept"] in lines
            and lines[e["kept"]]["kind"] == "ridge"
            and lines[e["kept"]].get("source") in solver.MACHINE
            and e["before"]["id"] not in lines
            and e["before"].get("source") in solver.MACHINE
        )
    ]


def apply(photo, roof, g, graph, points=None):
    # A retained ridge may have since been signed, relabelled, or its removed
    # neighbour reinstated. Exclude those stale instructions from inference only.
    review = graph["reviewCrests"]
    current = {
        **graph,
        "pointPlaneEdits": eligible_history(graph),
        "reviewCrests": {**review, "pointPlaneEdits": eligible_history(review)},
    }
    out = solver.apply(photo, roof, g, current, points)
    for result, original in ((out, graph), (out["reviewCrests"], review)):
        if "pointPlaneEdits" in original:
            result["pointPlaneEdits"] = original["pointPlaneEdits"]
        else:
            result.pop("pointPlaneEdits")
    return out
