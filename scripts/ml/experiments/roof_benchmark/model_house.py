"""Expose the prior model house's actual roof faces and folds in its original image frame."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import line_merge, set_precision, transform
from shapely.geometry import LineString, Polygon, mapping, shape
from shapely.ops import unary_union

from ... import reference_registry as registry
from ...reference_agreement import lines_match
from ...roof_structure import _parts_from_faces, shared_edges
from ...rooflines import _classify_roofline
from ...scene_evaluation import polygon
from ...scene_experiment import digest
from ..address_model import metric_polygon
from . import roof_graph_review, roof_network_fit
from .reviews import face_agreement, unique_line_matches
from .surface import apices, feature, merge_parts
from .wing_evidence import evaluate


def run(benchmark, report, reviews):
    if not report.is_file():
        return None, []
    doc = json.loads(report.read_text())
    scene_id = doc["support_scene"]
    scene = json.loads((Path("data/scenes") / scene_id / "latest.json").read_text())
    key = doc["source_images"][scene_id]
    image = Path("data/scenes") / scene_id / (key + ".png")
    if key != scene["image_sha256"] or digest(image) != key or scene["centroid"] != doc["origin"]:
        raise ValueError("Changed model-house image or coordinate origin")
    model = doc["models"][doc["export_model"]]
    parsed = _parts_from_faces(
        [(p["ring_meters"], p["ring_z"]) for p in model["parts"]],
        doc["settings"]["eave_m"],
        model["roof_type"],
    )
    footprint = unary_union([set_precision(Polygon(p["coords"]), 1e-7) for p in parsed])
    wing_trial = None
    pair_path = report.parent / "compare/rotated-pair.json"
    if pair_path.exists() and doc["export_model"] == "registered_close_gables":
        pair = json.loads(pair_path.read_text())
        wide = json.loads((pair_path.parent / (pair["primary_case"] + ".json")).read_text())
        if wide["source_sha256"] != key:
            raise ValueError("Changed wide image for wing comparison")
        roof = metric_polygon(polygon(pair["predictions"]["registered_other"]), scene)
        support = metric_polygon(polygon(wide["predictions"]["repeated_assembly"]), scene)
        if footprint.symmetric_difference(roof).area > 0.01:
            raise ValueError("Wing comparison uses a different footprint")
        with Image.open(image) as aerial:
            wing_trial, candidate = evaluate(
                roof,
                support,
                parsed,
                aerial,
                scene["meters_to_pixel"],
                doc["settings"]["eave_m"],
                doc["settings"]["ridge_m"],
            )
        if candidate:
            parsed = candidate
    faces = merge_parts(parsed, footprint)
    edges = {k: [] for k in ("ridge", "valley", "hip")}
    for xy in shared_edges(parsed):
        kind = _classify_roofline(xy, parsed)
        if kind in edges:
            edges[kind].append(set_precision(LineString(xy), 1e-6))
    lines = []
    for kind, parts in edges.items():
        merged = line_merge(unary_union(parts))
        for line in merged.geoms if hasattr(merged, "geoms") else [merged]:
            if line.geom_type != "LineString" or line.is_empty:
                continue
            # Split at real turns, but join successive subdivisions of one straight crest.
            simple = list(line.simplify(0.005).coords)
            for first, last in pairwise(simple):
                seg = LineString([first, last])
                if seg.length < 0.15:
                    continue
                p = min(
                    faces,
                    key=lambda f: shape(f["geometry"]).distance(
                        seg.interpolate(0.5, normalized=True)
                    ),
                )
                a, b, c = p["plane"]
                lines.append(
                    feature(kind, seg, heights_m=[a * x + b * y + c for x, y in seg.coords])
                )
    features = faces + lines + apices(lines)
    frame = np.asarray(scene["meters_to_pixel"])
    def pixels(xy):
        return np.column_stack([xy, np.ones(len(xy))]) @ frame
    pixel_folds = [
        {"kind": fold["kind"], "points": pixels(fold["geometry"]["coordinates"])}
        for fold in lines
    ]
    with Image.open(image) as aerial:
        pixel_eave = transform(footprint, pixels)
        gsd = 1 / np.sqrt(abs(np.linalg.det(frame[:2])))
        hip_review = roof_graph_review.propose(aerial, pixel_eave, pixel_folds, gsd)
        network_review = roof_network_fit.fit(aerial, pixel_eave, pixel_folds, gsd)
    target = next((r for r in reviews["rows"] if r["scene"] == scene_id), None)
    agreement = None
    face_check = None
    reviewed = []
    if target is not None:
        import sqlite3
        from contextlib import closing

        from ...reference_agreement import reference_edges

        with closing(sqlite3.connect("file:data/reviews/eyes/eyes.sqlite?mode=ro", uri=True)) as db:
            payload = json.loads(
                db.execute(
                    'select payload from "references" where ref_id=?', (target["reference"],)
                ).fetchone()[0]
            )
        if payload["image_sha256"] != key:
            raise ValueError("Changed line review frame")
        obs = reference_edges({"scene_id": scene_id, "payload": payload}, scene)
        face_check = face_agreement(
            obs,
            registry.valid(shape(payload["geometry_local_m"]))[0],
            [shape(f["geometry"]) for f in faces],
        )
        reviewed = [feature(k, LineString(line)) for line, k in obs if k in edges]
        agreement = {}
        for kind in edges:
            pred = [list(shape(f["geometry"]).coords) for f in lines if f["kind"] == kind]
            expected = [xy for xy, k in obs if k == kind]
            agreement[kind] = {
                "reviewed": len(expected),
                "recovered": sum(any(lines_match(u, v) for u in pred) for v in expected),
                "proposed": len(pred),
                "matched_proposals": sum(any(lines_match(u, v) for v in expected) for u in pred),
                "unique_matches": unique_line_matches(expected, pred),
            }
    chip = "model-house.png"
    shutil.copyfile(image, benchmark / chip)
    record = {
        "id": "house-30286",
        "title": "27 Cambridge Road, Mooroolbark",
        "image": chip,
        "size": scene["image_width"],
        "use": "residential",
        "split": "model house",
        "source_sha256": key,
        "frame": scene["meters_to_pixel"],
        "footprint": mapping(footprint),
        "features": features,
        "reviewed_features": reviewed,
        "comparison": agreement,
        "face_check": face_check,
        "wing_trial": wing_trial,
        "hip_review": {**hip_review, "coordinate_frame": "original full image pixels"},
        "roof_network_review": {**network_review, "coordinate_frame": "original full image pixels"},
        "counts": dict(Counter(f["kind"] for f in features)),
        "settings": doc["settings"],
        "model_sha256": digest(report),
    }

    def geographic(xy):
        return np.asarray(registry.local_to_lonlat(xy, scene))

    geo = [
        {
            "type": "Feature",
            "geometry": mapping(transform(shape(f["geometry"]), geographic)),
            "properties": {
                "case": record["id"],
                "layer": "model_house",
                "kind": f["kind"],
                "datum": "assumed local elevation",
                **{k: v for k, v in f.items() if k not in ("geometry", "kind", "plane")},
                **(
                    {
                        "plane_local_m": f["plane"],
                        "plane_origin_lonlat": [doc["origin"]["lon"], doc["origin"]["lat"]],
                        "slope_deg": round(
                            float(np.degrees(np.arctan(np.linalg.norm(f["plane"][:2])))), 2
                        ),
                    }
                    if "plane" in f
                    else {}
                ),
            },
        }
        for f in [feature("roof", footprint), *features]
    ]
    return record, geo
