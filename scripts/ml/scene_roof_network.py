"""Review machine roof lines on the signed, native aerial. All positions returned are scene pixels."""

import hashlib
import io
import math
import re

import numpy as np
from PIL import Image
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, shape

from .experiments.roof_benchmark import roof_graph_review, roof_network_fit
from .experiments.roof_benchmark.structure import from_image
from .reference_agreement import model_lines

VERSION = "scene-folds-v1.1"
KINDS = {"ridge", "hip", "valley"}
ID = re.compile(r"[a-zA-Z0-9_-]{1,100}")
SHA = re.compile(r"[0-9a-f]{64}")


def grid(scene):
    matrix = np.asarray(scene["meters_to_pixel"], dtype=float)
    if matrix.shape != (3, 2) or not np.isfinite(matrix).all():
        raise ValueError("Missing native image registration")
    scales = np.linalg.svd(matrix[:2], compute_uv=False)
    if scales[1] <= 0 or scales[0] / scales[1] > 1.01:
        raise ValueError("The optical fit requires a registered square-pixel image")
    return matrix, 1 / math.sqrt(scales[0] * scales[1])


def machine_lines(obj, matrix):
    metric = [(p, k) for p, k in model_lines(obj) if k in KINDS]
    if not metric:
        ann = obj.get("roof_annotation") or {}
        vertices = ann.get("vertices", [])
        for edge in ann.get("edges", []):
            a, b = edge.get("a"), edge.get("b")
            if edge.get("kind") in KINDS and all(type(i) is int and 0 <= i < len(vertices) for i in (a, b)):
                metric.append(([vertices[a][:2], vertices[b][:2]], edge["kind"]))
    lines = []
    for p, kind in metric:
        points = np.asarray(p, dtype=float)
        if points.shape == (2, 2) and np.isfinite(points).all() and not np.array_equal(points[0], points[1]):
            lines.append({"id": f"fold-{len(lines) + 1}", "kind": kind,
                          "points": (np.c_[points, [1, 1]] @ matrix).tolist()})
    return lines


def seed_lines(photo, eave, gsd):
    x, y, xx, yy = eave.bounds
    pad = math.ceil(2 / gsd)
    lft, top = max(0, math.floor(x) - pad), max(0, math.floor(y) - pad)
    chip = photo.crop((lft, top, min(photo.width, math.ceil(xx) + pad), min(photo.height, math.ceil(yy) + pad)))
    cx, cy = lft + chip.width / 2, top + chip.height / 2
    metric = affine_transform(eave, [gsd, 0, 0, -gsd, -cx * gsd, cy * gsd])
    model = from_image(metric, chip, gsd)
    lines = []
    if model["status"] != "unresolved_coplanar" and model["family"] != "flat":
        for feature in model["features"]:
            if feature["kind"] in KINDS:
                geom = affine_transform(shape(feature["geometry"]), [1 / gsd, 0, 0, -1 / gsd, cx, cy])
                lines.append({"id": f"fold-{len(lines) + 1}", "kind": feature["kind"], "points": list(geom.coords)})
    return lines, model["family"], model["status"]


def compact(lines):
    return [{"id": line["id"], "kind": line["kind"],
             "points": [[round(float(x), 6), round(float(y), 6)] for x, y in line["points"]]} for line in lines]


def review_network(photo, eave, lines, gsd, evidence=None):
    """Shared optical and topology rules for a pitched roof, with optional verified end-wall evidence."""
    fitted = roof_network_fit.fit(photo, eave, lines, gsd)
    hip = roof_graph_review.propose(photo, eave, lines, gsd)
    if evidence is not None:
        packet, image_sha = evidence
        hip = roof_graph_review.apply_gable_observation(hip, packet, image_sha)
    fitted_lines = fitted["lines"]
    junctions = roof_graph_review.junctions(fitted_lines, gsd) if fitted["status"] == "optical_fit" else hip["junctions"]
    return {"status": fitted["status"], "before": compact(lines),
            "revised": compact(fitted_lines) if fitted["status"] == "optical_fit" else [],
            "junctions": [j["point"] for j in junctions], "maximumMoveM": fitted["maximumMoveM"],
            "hipCandidates": compact(hip["candidates"]), "hipAlternatives": compact(hip["reviewAlternatives"]),
            "contextDecisions": hip["contextDecisions"]}


def inspect_roof(scene, obj, photo, *, evidence=None):
    if photo.size != (scene["image_width"], scene["image_height"]):
        raise ValueError("Source dimensions differ from the registered frame")
    if obj["kind"] != "building":
        raise ValueError("Select a building")
    if evidence is not None:
        if evidence["sceneId"] != scene["id"] or evidence["objectId"] != obj["id"]:
            raise ValueError("Document packet belongs to a different roof")
        evidence = (evidence["packet"], scene["image_sha256"])
    if (obj.get("structure_kind") == "shade-sail" or obj.get("status") in ("superseded", "rejected")
            or obj.get("manual_template") or obj.get("roof_geometry_source") == "reviewer-template"
            or obj.get("roof_line_edits")):
        return {"status": "excluded_structure"}
    eave = Polygon(obj["ring"], obj.get("holes") or [])
    if eave.is_empty or not eave.is_valid or eave.area <= 0:
        return {"status": "invalid_outline"}
    x, y, xx, yy = eave.bounds
    if obj.get("clipped_by_frame") or min(x, y) <= 1 or xx >= photo.width - 1 or yy >= photo.height - 1:
        return {"status": "needs_wider_image"}
    matrix, gsd = grid(scene)
    family = obj.get("roof_type")
    if (obj.get("roof_form_evidence") or {}).get("representation") == "unresolved_coplanar":
        return {"status": "unresolved_form"}
    if family == "flat":
        return {"status": "flat_model", "family": family}
    lines = machine_lines(obj, matrix)
    source = "saved_lines" if lines else "aerial_seed"
    if not lines:
        if eave.area * gsd**2 < 1:
            return {"status": "below_fit_area", "input": source}
        lines, family, seed_status = seed_lines(photo, eave, gsd)
        if not lines:
            status = "flat_model" if family == "flat" and seed_status != "unresolved_coplanar" else "unresolved_form"
            return {"status": status, "family": family, "input": source}
    return {**review_network(photo, eave, lines, gsd, evidence), "input": source, "family": family}


def read_source(directory, scene):
    sha = scene["image_sha256"]
    if not SHA.fullmatch(sha):
        raise ValueError("Invalid aerial identity")
    raw = (directory / f"{sha}.png").read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("Aerial bytes differ from the registered image")
    with Image.open(io.BytesIO(raw)) as img:
        return img.convert("RGB")
