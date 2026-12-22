"""Measure the registered drawing against edited lines and test other building uses on separate aerials."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Polygon, shape

from . import scene_roof_network as network
from .experiments.roof_benchmark.fold_coverage import coverage
from .experiments.roof_benchmark.reviews import unique_line_matches
from .query_scene_folds import query
from .reference_registry import LABEL_TIERS, line_edits, review_tier
from .scene_experiment import digest
from .scene_training import atomic_json


def read(path):
    return json.loads(path.read_bytes())


def compare(row, references, to_meters):
    scores = {}
    start = row.get("before", []) if row.get("input") != "aerial_seed" else []
    end = row.get("revised") or row.get("before", [])
    for label, lines in (("before", start), ("after", end)):
        scores[label] = {}
        for kind in sorted(network.KINDS):
            ref = [pts for cls, pts in references if cls == kind]
            pred = [to_meters(x["points"]) for x in lines if x["kind"] == kind]
            lengths = coverage(ref, pred)
            scores[label][kind] = {
                "marked": len(ref), "matched": unique_line_matches(ref, pred),
                "proposed": len(pred), "referenceM": lengths["human"]["totalM"],
                "coveredM": lengths["human"]["matchedM"],
            }
    return scores


def totals(cases):
    return {phase: {kind: {field: sum(case["scores"][phase][kind][field] for case in cases)
                           for field in ("marked", "matched", "proposed", "referenceM", "coveredM")}
                    for kind in sorted(network.KINDS)} for phase in ("before", "after")}


def model_object(edit, objects):
    ring = Polygon(edit["ring"], edit.get("holes") or [])
    if not ring.is_valid or ring.is_empty:
        return None
    matches = []
    for obj in objects:
        if obj["kind"] != "building":
            continue
        other = Polygon(obj["ring"], obj.get("holes") or [])
        if not other.is_valid or not ring.intersects(other):
            continue
        iou = ring.intersection(other).area / ring.union(other).area
        if obj["id"] == edit["id"] and iou >= 0.5:
            return obj
        matches.append((iou, obj["id"], obj))
    matches.sort(key=lambda x: -x[0])
    if matches and matches[0][0] >= 0.5 and (len(matches) == 1 or matches[0][0] - matches[1][0] >= 0.1):
        return matches[0][2]
    return None


def human_cases(data):
    cases, skipped = [], []
    for file in sorted((data / "scenes").glob("*/review.json")):
        review = read(file)
        edits = [o for o in review.get("objects", []) if line_edits(o).get("edges")
                 and o.get("status") not in ("rejected", "superseded")]
        if not edits:
            continue
        scene = read(file.parent / "latest.json")
        for edit in edits:
            key = {"scene": scene["id"], "reviewObject": edit["id"]}
            if scene["model_signature"] != review["model_signature"]:
                skipped.append({**key, "reason": "changed_snapshot"})
                continue
            obj = model_object(edit, scene["objects"])
            if obj is None:
                skipped.append({**key, "reason": "ambiguous_roof_match"})
                continue
            tier, provenance, independent = review_tier(edit, obj["ring"], model_verified=True,
                                                       model_holes=obj.get("holes") or [])
            if tier not in LABEL_TIERS or not independent:
                skipped.append({**key, "reason": provenance})
                continue
            # Only the machine object and photograph are passed into prediction.
            row = query(data, scene["id"], obj["id"], scene["model_signature"])
            marks = edit["roof_line_edits"]
            ref = [(edge["kind"], [marks["vertices"][edge[k]][:2] for k in ("a", "b")]) for edge in marks["edges"]]
            frame = scene["pixel_to_meters"]
            def to_meters(points, affine=frame):
                return (np.c_[points, np.ones(len(points))] @ affine).tolist()
            cases.append({**key, "modelObject": obj["id"], "signature": scene["model_signature"],
                          "sourceSha256": scene["image_sha256"], "reviewSha256": digest(file),
                          "checked": bool(marks.get("checked")), "status": row["status"],
                          "scores": compare(row, ref, to_meters)})
    return {"cases": cases, "skipped": skipped, "totals": totals(cases)}


def city_cases(root):
    catalog = read(Path(__file__).parent / "experiments/roof_benchmark/melbourne-2018.json")
    cases = []
    for case in catalog["cases"]:
        id_ = case["id"]
        meta = read(root / "chips" / (id_ + ".json"))
        det = read(root / "detections" / (id_ + ".json"))
        structure = read(root / "structure" / (id_ + ".json"))
        gsd, size, sha = meta["gsd_m"], meta["size"], meta["source_sha256"]
        if not (sha == det["source_sha256"] == structure["image_sha256"] == digest(root / "chips" / meta["image"])
                and det["id"] == meta["id"] == structure["case"] == id_):
            raise ValueError(f"Source mismatch for {id_}")
        rgb, target = structure["rgb"], det["predictions"]["dual_prompt"]
        matrix = [[1 / gsd, 0], [0, -1 / gsd], [size / 2, size / 2]]
        scene = {"id": id_, "image_width": size, "image_height": size, "image_sha256": sha, "meters_to_pixel": matrix}
        if target:
            eave = shape(target["geometry"])
            obj = {"id": id_, "kind": "building", "ring": list(eave.exterior.coords),
                   "holes": [list(h.coords) for h in eave.interiors], "roof_type": rgb.get("family"),
                   "roof_form_evidence": {"representation": rgb["status"]},
                   "roof_lines": [{"kind": f["kind"], "line_meters": f["geometry"]["coordinates"]}
                                  for f in rgb["features"] if f["kind"] in network.KINDS]}
            with Image.open(root / "chips" / meta["image"]) as image:
                row = network.inspect_roof(scene, obj, image)
        else:
            row = {"status": "no_roof_detection"}
        record = {"case": id_, "use": case["use"], "split": case["split"], "group": case["group"],
                  "sourceSha256": sha, "status": row["status"], "lines": len(row.get("before", []))}
        surface = structure.get("measured")
        if surface is not None:
            raster = root / "elevation" / (id_ + ".npy")
            height = read(raster.with_suffix(".json"))
            if (structure["elevation_sha256"] != digest(raster) or height["sha256"] != structure["elevation_sha256"]
                    or height["anchor_mga55"] != meta["anchor_mga55"] or height["gsd_m"] != gsd):
                raise ValueError(f"Height source mismatch for {id_}")
            ref = [(f["kind"], f["geometry"]["coordinates"]) for f in surface["features"] if f["kind"] in network.KINDS]
            def to_meters(points, centre=size / 2, scale=gsd):
                return ((np.asarray(points) - centre) * [scale, -scale]).tolist()
            record.update(elevationSha256=structure["elevation_sha256"], surfaceFolds=len(ref),
                          scores=compare(row, ref, to_meters))
        cases.append(record)
    measured = [r for r in cases if "scores" in r]
    return {"cases": cases, "uses": dict(Counter(r["use"] for r in cases)), "elevationTotals": totals(measured),
            "heldOutElevationTotals": totals([r for r in measured if r["split"] == "test"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["humans", "building-uses"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--city", type=Path, default=Path(".run/roof-use-benchmark-20261120"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = human_cases(args.data) if args.mode == "humans" else city_cases(args.city)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, output)
