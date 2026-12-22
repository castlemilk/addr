"""Check unedited saved model graphs against independent edits in the same source image."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely import union_all
from shapely.geometry import LineString, Point, shape
from shapely.ops import nearest_points, polygonize, unary_union

from ... import reference_agreement as agreement
from ... import reference_registry as registry
from ...scene_experiment import digest
from .surface import merge_parts

KINDS = ("ridge", "valley", "hip")


def face_agreement(edges, outline, proposed_faces):
    """Score bounded 2-D regions implied by edited folds and the saved eave outline."""
    lines = []
    for xy, _ in edges:
        ends = np.array(xy, dtype=float, copy=True)
        for i in range(2):
            point = Point(ends[i])
            if not outline.contains(point):
                continue
            nearest = np.asarray(nearest_points(point, outline.boundary)[1].coords[0])
            offset = nearest - ends[i]
            distance = np.linalg.norm(offset)
            if 1e-7 < distance <= 0.5:
                # Cross the eave by two centimetres to node both segments on the same grid.
                ends[i] = nearest + 0.02 * offset / distance
        lines.append(LineString(ends))
    internal = unary_union(lines).intersection(outline.buffer(-0.4))
    graph = union_all([outline.boundary, *lines], grid_size=0.005)
    closed = [
        p
        for p in polygonize(graph)
        if p.area >= 2
        and outline.covers(p.representative_point())
        and p.boundary.buffer(0.03).intersection(internal).length >= 1
        and graph.intersection(p.buffer(-0.2)).length < 0.5
    ]
    scores = np.array(
        [[p.intersection(q).area / p.union(q).area for q in proposed_faces] for p in closed]
    )
    matched = []
    if closed and proposed_faces:
        # More one-to-one matches at the threshold take precedence over fractional overlap.
        valid = scores >= 0.5
        a, b = linear_sum_assignment(scores + valid * (max(scores.shape) + 1), maximize=True)
        matched = [float(scores[i, j]) for i, j in zip(a, b, strict=True) if valid[i, j]]
    return {
        "closed_regions": len(closed),
        "matched_at_half_overlap": len(matched),
        "matched_iou": [round(v, 4) for v in matched],
        "reference_roof_fraction": round(
            unary_union(closed).intersection(outline).area / outline.area, 4
        )
        if closed
        else 0.0,
    }


def unique_line_matches(targets, guesses):
    """Typed segments match once, with at least half of each length supported."""
    return len(line_match_pairs(targets, guesses))


def line_match_pairs(targets, guesses):
    """Return the human/prediction indices from the same one-to-one benchmark."""
    if not targets or not guesses:
        return []
    scores = np.zeros((len(targets), len(guesses)))
    for i, t in enumerate(targets):
        for j, g in enumerate(guesses):
            if not agreement.lines_match(t, g):
                continue
            a, b = LineString(t), LineString(g)
            near_a = (
                b.intersection(a.buffer(agreement.LINE_DISTANCE_M, cap_style="flat")).length
                / b.length
            )
            near_b = (
                a.intersection(b.buffer(agreement.LINE_DISTANCE_M, cap_style="flat")).length
                / a.length
            )
            scores[i, j] = min(near_a, near_b)
    valid = scores >= 0.5
    i, j = linear_sum_assignment(scores + valid * (max(scores.shape) + 1), maximize=True)
    return [(int(a),int(b)) for a,b in zip(i,j,strict=True) if valid[a,b]]


def audit(root=Path(".")):
    dbpath = root / "data/reviews/eyes/eyes.sqlite"
    if not dbpath.exists():
        return {"status": "reference_registry_unavailable", "rows": [], "by_kind": {}}
    with closing(sqlite3.connect(f"file:{dbpath}?mode=ro", uri=True)) as db:
        docs = db.execute("""select ref_id,scene_id,object_id,payload from "references"
                            where tier in ('T1','T2') and source_kind='review' order by ref_id""").fetchall()
    counts = {kind: Counter() for kind in KINDS}
    rows = []
    used = set()
    for ref_id, scene_id, object_id, raw in docs:
        payload = json.loads(raw)
        if not (
            payload.get("independent_geometry")
            and payload.get("edges")
            and payload.get("provenance") == "review:roof_line_edits"
        ):
            continue
        ref = {"scene_id": scene_id, "payload": payload}
        path = root / "data/scenes" / scene_id / "latest.json"
        scene = json.loads(path.read_text()) if path.exists() else {}
        row = {
            "reference": ref_id,
            "scene": scene_id,
            "review_object": object_id,
            "image_sha256": payload.get("image_sha256"),
            "linework_checked": payload.get("checked") is True,
        }
        row["image_match"] = agreement.image_identity(ref, scene) == "same_image"
        observed = [(e.get("kind")) for e in payload["edges"]]
        predicted = []
        edges = []
        if row["image_match"]:
            edges = agreement.reference_edges(ref, scene)
            refpoly = agreement.reference_polygon(ref, scene)
            faces = []
            candidates = []
            for obj in scene["objects"]:
                if (
                    obj.get("kind") != "building"
                    or obj.get("source") != "sam3-text-onnx"
                    or obj.get("geometry_reviewed")
                    or obj.get("roof_geometry_source") not in ("image-guided-prior",)
                    or (scene_id, obj["id"]) in used
                ):
                    continue
                polygon = registry.valid(registry.local_polygon(obj, scene))[0]
                iou = refpoly.intersection(polygon).area / refpoly.union(polygon).area
                if iou >= 0.5:
                    candidates.append((iou, obj["id"] == object_id, obj["id"], obj))
            if candidates:
                iou, _, oid, obj = max(candidates, key=lambda v: v[:3])
                used.add((scene_id, oid))
                predicted = agreement.model_lines(obj)
                model_poly = registry.valid(registry.local_polygon(obj, scene))[0]
                faces = [
                    shape(f["geometry"])
                    for f in merge_parts(obj.get("roof_parts") or [], model_poly)
                ]
                row.update(model_object=oid, outline_iou=round(iou, 4), model_sha256=digest(path))
            row["faces"] = face_agreement(edges, refpoly, faces)
        by_kind = {}
        for kind in KINDS:
            targets = [p for p, k in edges if k == kind]
            guesses = [p for p, k in predicted if k == kind]
            matched = sum(any(agreement.lines_match(t, g) for g in guesses) for t in targets)
            matched_pred = sum(any(agreement.lines_match(t, g) for t in targets) for g in guesses)
            n = {
                "reviewed": observed.count(kind),
                "recovered": matched,
                "proposed": len(guesses),
                "matched_proposals": matched_pred,
                "unique_matches": unique_line_matches(targets, guesses),
            }
            counts[kind].update(n)
            by_kind[kind] = n
        row["by_kind"] = by_kind
        rows.append(row)
    checked = [r for r in rows if r["linework_checked"]]
    return {
        "status": "scored",
        "tolerance_m": agreement.LINE_DISTANCE_M,
        "angle_deg": agreement.LINE_ANGLE_DEG,
        "by_kind": {k: dict(v) for k, v in counts.items()},
        "checked_graphs": len(checked),
        "checked_by_kind": {
            k: {field: sum(r["by_kind"][k][field] for r in checked) for field in counts[k]}
            for k in KINDS
        },
        "rows": rows,
    }
