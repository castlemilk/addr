"""Bring independently drawn Vicmap junctions into the frame of the reviewed aerial."""

import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from .intersecting_pitch_evidence import units

INDEX = Path(__file__).parent / "data/fold-model/vicmap-valley-junctions.json"


@cache
def registered():
    if not INDEX.exists():
        return {}
    atlas = json.loads(INDEX.read_bytes())
    data = json.dumps(atlas["frames"], sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(data).hexdigest() != atlas["geometrySha256"]:
        raise ValueError("Native valley registration changed")
    return atlas["frames"]


def for_frame(photo, roof, g):
    if not photo:
        return []
    for item in registered().get(photo, []):
        outline = Polygon(item["ring"], item["holes"])
        if roof.hausdorff_distance(outline) * g <= 0.24 and roof.intersection(
            outline
        ).area >= 0.98 * max(roof.area, outline.area):
            return item["junctions"]
    return []


def apply(graph, witnesses, roof, g, paths, scores, card, family, views):
    from .intersecting_pitch_valleys import insert, same_branch

    if not witnesses:
        return graph, [], []
    result = graph
    accepted, replaced = [], []
    for w in witnesses:
        p = np.array(w["points"], float)
        peer = np.array(w["crest"], float)
        if not roof.covers(LineString(p)) or not roof.buffer(0.002 / g).covers(LineString(peer)):
            continue
        # The optical evidence on the source drawing must agree with the native map model.
        profile = [v.profiles(((p - v.origin) * v.scale)[None])[0] for v in views]
        if not profile or max(q[8] for q in profile) < 3:
            continue
        explicit = w["type"] == "resolved crossing"
        if not explicit:
            peers = same_branch(p * g, paths * g, 0.35)
            ends = (
                np.minimum(
                    np.linalg.norm(paths - p, axis=2).max(1),
                    np.linalg.norm(paths - p[::-1], axis=2).max(1),
                )
                * g
                if len(paths)
                else np.empty(0)
            )
            matching = peers & (ends < 0.65)
            if not matching.any() or max(scores[matching]) < card["anchoredAdd"]:
                continue
        # Keep a single valley along the drainage path, preserving all adjacent crests.
        old = [q for q in result["lines"] if q["kind"] == "valley" and len(q["points"]) == 2]
        duplicate = [
            q
            for q, hit in zip(
                old, same_branch(p * g, [np.array(q["points"]) * g for q in old], 0.66), strict=True
            )
            if hit
        ]
        if duplicate and not explicit:
            continue
        if len(duplicate) > 1 or any(
            q.get("faces")
            or q.get("faceSpans")
            or q.get("inferredUnderCanopy")
            or q.get("source") in ("human", "reviewer")
            for q in duplicate
        ):
            continue
        temporary = result
        if duplicate:
            temporary = {
                **result,
                "lines": [q for q in result["lines"] if q["id"] != duplicate[0]["id"]],
            }
        # Use the actual junction on the drawing's crest wherever its position is resolved.
        crest = LineString(peer)
        i = int(np.argmin([crest.distance(Point(e)) for e in p]))
        compatible = [
            LineString(q["points"])
            for q in temporary["lines"]
            if q["kind"] == "ridge"
            and len(q["points"]) == 2
            and abs(units(np.subtract(*q["points"])) @ units(peer[1] - peer[0])) > 0.94
        ]
        contact = min(compatible, key=lambda c: c.distance(Point(p[i])), default=None)
        near = contact is not None and contact.distance(Point(p[i])) * g <= 0.50
        if near:
            p[i] = contact.interpolate(contact.project(Point(p[i]))).coords[0]
        else:
            continue
        updated = insert(temporary, p, roof, g, w["score"], family)
        if updated is None:
            continue
        code = updated["lines"][-1]["id"]
        updated["lines"][-1].update(
            source="registered native valley junction",
            nativeChip=w["chip"],
            junctionOnDrawnCrest=near,
            nativeEvidence=w["type"],
        )
        result = updated
        accepted.append(code)
        replaced.extend(q["id"] for q in duplicate)
    return result, accepted, replaced
