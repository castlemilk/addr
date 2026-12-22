"""Combine learned two-dimensional fold evidence and the independent geometric roof estimate."""

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

from .scene_fold_evidence import measure, observed_segments
from .scene_roof_network import grid, machine_lines

VERSION = "rgb-geometry-folds-v1"


def _add_branch(row, paths, roof, gsd):
    """Anchor a new fold to the graph or the eave. Preserve existing connectivity."""
    ends = np.asarray(row["points"], float)
    anchored = False
    for i, xy in enumerate(ends.copy()):
        pt = Point(xy)
        closest = min(paths, key=pt.distance)
        if closest.distance(pt) * gsd <= 0.65:
            ends[i] = nearest_points(closest, pt)[0].coords[0]
            anchored = True
        elif pt.distance(roof.boundary) * gsd <= 0.40:
            anchored = True
    path = LineString(ends)
    if not anchored or path.length * gsd < 1.5 or not roof.buffer(0.002).covers(path):
        return None
    for other in paths:
        hit = path.intersection(other)
        if not hit.is_empty and (
            hit.geom_type != "Point" or hit.distance(path.boundary) * gsd > 0.06
        ):
            return None
        a = np.diff(ends, axis=0)[0]
        b = np.diff(np.asarray(other.coords), axis=0)[0]
        if abs(a @ b) > 0.96 * np.linalg.norm(a) * np.linalg.norm(b):
            if (
                path.intersection(other.buffer(0.65 / gsd, cap_style="flat")).length
                > 0.25 * path.length
            ):
                return None
    return {**row, "points": ends.round(3).tolist()}


def _combined_geometry(scene, obj, photo, learned):
    """No external drawing or review is available to this decision."""
    affine, gsd = grid(scene)
    prior = machine_lines(obj, affine)
    raw = learned["lines"]
    result = {
        "version": VERSION,
        "checkpointSha256": learned["checkpointSha256"],
        "strategy": "geometry",
        "lines": prior,
        "added": 0,
    }
    if not raw:
        return result
    if not prior:
        return {**result, "strategy": "image", "lines": raw}
    roof = Polygon(obj["ring"], obj.get("holes") or [])
    origin, observed = observed_segments(photo, roof, gsd)
    old = measure(prior, observed, origin, gsd)
    new = measure(raw, observed, origin, gsd)
    if (
        old["needsRetrace"]
        and new["supportedM"] >= old["supportedM"] + 1
        and new["supportedShare"] >= old["supportedShare"] + 0.10
    ):
        return {**result, "strategy": "image", "lines": raw}
    support = {line["id"]: line for line in new["lines"]}
    paths = [LineString(line["points"]) for line in prior]
    additions = []
    for line in sorted(raw, key=lambda r: -r["score"]):
        evidence = support[line["id"]]
        if (
            line["score"] < 0.72
            or evidence["lengthM"] < 1.5
            or evidence["supportedM"] < 0.60 * evidence["lengthM"]
        ):
            continue
        addition = _add_branch(line, paths, roof, gsd)
        if addition is not None:
            additions.append(addition)
            paths.append(LineString(addition["points"]))
    if additions:
        result.update(strategy="augmented", lines=prior + additions, added=len(additions))
    return result


def _with_branches(scene, obj, photo, learned):
    """Keep the previous joint graph decision stable while evaluating newly measured branches."""
    extra = [row for row in learned["lines"] if row.get("source") == "surveyedBranch"]
    if not extra:
        return _combined_geometry(scene, obj, photo, learned)
    from .valley_branch_model import joins_graph

    prior = [row for row in learned["lines"] if row.get("source") != "surveyedBranch"]
    result = _combined_geometry(scene, obj, photo, {**learned, "lines": prior})
    if result["strategy"] == "image" or not result["lines"]:
        return {**result, "strategy": "image", "lines": learned["lines"]}
    roof = Polygon(obj["ring"], obj.get("holes") or [])
    _, gsd = grid(scene)
    lines = list(result["lines"])
    for row in extra:
        if joins_graph(np.array(row["points"]), lines, roof, gsd):
            lines.append(row)
    count = len(lines) - len(result["lines"])
    if count:
        return {**result, "lines": lines, "added": result["added"] + count, "strategy": "augmented"}
    return result


def compose(scene, obj, photo, learned):
    result = _with_branches(scene, obj, photo, learned)
    if "branchCandidateCount" in learned:
        from .valley_priority import next_checks

        affine, gsd = grid(scene)
        result["reviewQueue"] = next_checks(
            photo,
            Polygon(obj["ring"], obj.get("holes") or []),
            gsd,
            machine_lines(obj, affine),
            result["lines"],
            learned,
        )
    return result


def trace_trial_drawing(scene, obj, photo, learned, *, detail_cache=None):
    """Apply the opt-in trace model to the exact drawing and review budget served by v5."""
    from . import roof_fold_detail, valley_traces

    result = compose(scene, obj, photo, learned)
    if "reviewQueue" not in result:
        return result
    _, gsd = grid(scene)
    roof = Polygon(obj["ring"], obj.get("holes") or [])
    detail = roof_fold_detail.registered_detail(scene, photo, roof, gsd, detail_cache)
    lines, checks = valley_traces.propose(photo, roof, gsd, result["reviewQueue"], result["lines"], detail=detail)
    return {**result, "lines": lines, "reviewQueue": checks, "valleyTraceVersion": valley_traces.VERSION,
            "valleyTraceSha256": valley_traces.checkpoint()[1], "baselineCheckpointSha256": learned["checkpointSha256"]}
