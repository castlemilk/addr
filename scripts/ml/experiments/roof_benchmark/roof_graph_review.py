"""Use the fitted ridge/valley network to assess missing hips and cross-view gable evidence."""

from __future__ import annotations

from collections import Counter

import numpy as np
from shapely.geometry import LineString, Point

from ...roof_topology import SUPPORT_RULES
from . import hip_detector, hip_end_caps
from .roof_plan_text import words

VERSION = "connected-roof-review-v3"


def junctions(lines, gsd):
    """Find plan-view branch points with diverging arms, including an end meeting a through-ridge."""
    folds = [
        (r.get("id", f"fold-{i + 1}"), r["kind"], LineString(r["points"]))
        for i, r in enumerate(lines)
        if r["kind"] in ("ridge", "valley", "hip")
    ]
    tol = 0.12 / gsd
    seen = []
    result = []
    for _, _, line in folds:
        for xy in (line.coords[0], line.coords[-1]):
            point = Point(xy)
            if any(point.distance(other) <= tol for other in seen):
                continue
            seen.append(point)
            arms = []
            members = []
            for fid, kind, branch in folds:
                if branch.length <= 2 * tol or point.distance(branch) > tol:
                    continue
                along = branch.project(point)
                for sign, distance in ((-1, along), (1, branch.length - along)):
                    if distance <= tol:
                        continue
                    tip = branch.interpolate(along + sign * min(distance, 0.6 / gsd))
                    ray = np.asarray(tip.coords[0]) - np.asarray(
                        branch.interpolate(along).coords[0]
                    )
                    norm = np.linalg.norm(ray)
                    if norm and not any(ray @ unit / norm > 0.975 for unit in arms):
                        arms.append(ray / norm)
                members.append((fid, kind))
            if len(arms) >= 3 and any(k == "ridge" for _, k in members):
                result.append(
                    {
                        "point": list(xy),
                        "arms": len(arms),
                        "foldIds": [i for i, _ in members],
                        "types": dict(Counter(k for _, k in members)),
                    }
                )
    return result


def _cuts_fold(edge, locked, gsd):
    path = LineString(edge["points"])
    # A candidate may end at a crest. Crossing any folded surface in the middle is a conflict.
    endpoints = (
        Point(path.coords[0]).buffer(0.35 / gsd).union(Point(path.coords[-1]).buffer(0.35 / gsd))
    )
    interior = path.difference(endpoints)
    return any(interior.intersects(fold) for fold in locked)


def propose(image, eave, lines, gsd):
    prior = hip_end_caps.propose(image, eave, lines, gsd)
    out = {
        **prior,
        "version": VERSION,
        "junctions": junctions(lines, gsd),
        "networkConflicts": [],
        "contextDecisions": [],
    }
    if prior["status"] in ("existing_hips", "no_pitched_crest", "unsupported_eave"):
        return out
    ridges = [LineString(r["points"]) for r in lines if r["kind"] == "ridge"]
    locked = ridges + [LineString(r["points"]) for r in lines if r["kind"] == "valley"]
    for field in ("candidates", "reviewAlternatives"):
        out[field] = []
        for edge in prior[field]:
            if _cuts_fold(edge, locked, gsd):
                out["networkConflicts"].append(edge["id"])
            else:
                out[field].append(edge)
    eligible = {r["id"] for r in prior["withheldCorners"] if r["reason"] == "single optical cue"}
    if eligible:
        corners = hip_detector.propose(image, eave, lines, gsd)["candidates"]
        for edge in corners:
            if edge["id"] not in eligible:
                continue
            e = edge["evidence"]
            if (
                e["interiorLineCoverage"] < SUPPORT_RULES["line_overlap_share"]
                and e["faceContrastL"] < SUPPORT_RULES["crease_threshold_l"]
            ):
                continue
            start, end = Point(edge["points"][0]), Point(edge["points"][-1])
            if min(end.distance(f) for f in ridges) * gsd > 0.35:
                continue
            if _cuts_fold(edge, locked, gsd):
                out["networkConflicts"].append(edge["id"])
                continue
            offered = out["candidates"] + out["reviewAlternatives"]
            if any(start.distance(Point(f["points"][0])) * gsd <= 0.65 for f in offered):
                continue
            out["reviewAlternatives"].append(
                {
                    **edge,
                    "confidence": "uncertain",
                    "evidence": {
                        **e,
                        "reviewReason": "Interior optical cue reaches an existing crest without crossing a fold",
                    },
                }
            )
    out["status"] = (
        "image_supported"
        if out["candidates"]
        else "ends_need_review"
        if out["reviewAlternatives"]
        else "no_image_support"
    )
    return out


def apply_gable_observation(review, packet, source_sha):
    """Bind an explicit visual end-wall reading to an addressed plan and a numbered street photo."""
    plan, photo, observation = packet["plan"], packet["photo"], packet["observation"]
    address = words(packet["address"])
    if not (
        source_sha
        and packet["aerialSha256"] == source_sha
        and address
        and words(plan["address"]) == words(photo["address"]) == address
        and plan["kind"] == "floor_plan"
        and plan["combined"]["addressRead"]
        and photo["kind"] == "street_photo"
        and photo["combined"]["streetNumberRead"]
        and plan["sourceSha256"] == observation["planSha256"]
        and photo["sourceSha256"] == observation["photoSha256"]
        and len({source_sha, plan["sourceSha256"], photo["sourceSha256"]}) == 3
        and observation["kind"] == "visible_gable_front"
        and observation["assessment"].strip()
        and observation["component"] in {r["component"] for r in plan["combined"]["components"]}
    ):
        raise ValueError(
            "The roof, addressed plan, component and numbered exterior view must match"
        )
    end = next((e for e in review["ends"] if e["endId"] == observation["endId"]), None)
    if (
        end is None
        or LineString(end["endEave"]).hausdorff_distance(LineString(observation["endEave"])) > 0.25
    ):
        raise ValueError("The observed end differs from the frozen aerial network")
    keys = {r["id"] for r in end["lines"]}
    result = dict(review)
    result["ends"] = [
        {**e, "interpretation": "gable_verge", "tier": "exterior_view_reviewed"}
        if e["endId"] == end["endId"]
        else e
        for e in review["ends"]
    ]
    excluded = []
    for field in ("candidates", "reviewAlternatives"):
        result[field] = [r for r in review[field] if r["id"] not in keys]
        excluded.extend(r["id"] for r in review[field] if r["id"] in keys)
    result["contextDecisions"] = [
        *review["contextDecisions"],
        {
            "endId": end["endId"],
            "interpretation": "gable_verge",
            "component": observation["component"],
            "assessment": observation["assessment"],
            "reviewer": observation["reviewer"],
            "planSha256": plan["sourceSha256"],
            "photoSha256": photo["sourceSha256"],
            "aerialSha256": source_sha,
            "withheldHipIds": excluded,
        },
    ]
    if excluded and not result["candidates"]:
        result["status"] = (
            "ends_need_review" if result["reviewAlternatives"] else "gable_end_observed"
        )
    return result
