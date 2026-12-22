"""Replay native seam support for previously adjusted drawings and rank the remaining visual checks."""

import argparse
import csv
import io
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from .mooroolbark_register import BASE
from .query_scene_folds import cache_identity
from .roof_network_portfolio import recipe_hash
from .scene_fold_evidence import assess
from .scene_roof_network import read_source
from .scene_training import atomic_text


def run(data, moves):
    groups = defaultdict(list)
    with moves.open() as stream:
        for row in csv.DictReader(stream):
            groups[row["scene"]].append(row)
    counts = defaultdict(Counter)
    queue = []
    recipe = recipe_hash()
    for sid, rows in groups.items():
        directory = data / "scenes" / sid
        raw = (directory / "latest.json").read_bytes()
        scene = json.loads(raw)
        signature = scene["model_signature"]
        cache = json.loads((data / "roof-network" / sid / (signature + ".json")).read_bytes())
        if cache["identity"] != cache_identity(scene, raw, recipe):
            raise ValueError(f"Recompute stale drawings for {sid}")
        objects = {o["id"]: o for o in scene["objects"]}
        photo = read_source(directory, scene)
        for row in rows:
            oid = row["roof_object"]
            if row["evaluated_model_signature"] != signature:
                raise ValueError(f"Inventory refers to a different drawing for {sid}/{oid}")
            result = assess(scene, objects[oid], photo, cache["objects"][oid])
            audit = result["foldAudit"]
            earlier = result.get("fitAudit", audit)
            area = "Mooroolbark" if sid.startswith("mooroolbark-") else "Other captures"
            counts[area].update({"checked": 1, "flaggedEarlierFit": int(earlier["needsRetrace"]),
                                 "imageReviewed": int(result["status"] == "image_reviewed"),
                                 "remainingFlags": int(audit["needsRetrace"])})
            if audit["needsRetrace"]:
                weak = {line for j in audit["weakJunctions"] for line in j["weakLines"]}
                weak_m = sum(r["lengthM"] - r["supportedM"] for r in audit["lines"] if r["id"] in weak)
                queue.append({"area": area, "scene": sid, "roof_object": oid, "roof_family": row["roof_family"],
                              "weak_arms": len(weak), "unmatched_arm_m": round(weak_m, 2),
                              "image_supported_share": audit["supportedShare"], "scene_review": row["scene_review"]})
    return counts, sorted(queue, key=lambda r: (r["area"], -r["unmatched_arm_m"], r["scene"], r["roof_object"]))


def add_verified_addresses(queue, register):
    if not register.is_file():
        return
    with sqlite3.connect(register.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for row in queue:
            if row["area"] != "Mooroolbark":
                continue
            roof = row["scene"] + "/" + row["roof_object"]
            matches = db.execute("""SELECT pfi,title,address_result,pin_count,iou FROM coverage
                WHERE active AND numbered AND inside_boundary AND aerial_id=?""", (roof,)).fetchall()
            if len(matches) == 1:
                pfi, title, agreement, pins, iou = matches[0]
                if agreement == "both_sources" and pins == 1 and iou is not None and iou >= 0.70:
                    row.update(address=title, address_pfi=pfi)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--moves", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--register", type=Path, default=BASE / "current.sqlite")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    counts, queue = run(args.data, args.moves)
    add_verified_addresses(queue, args.register)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=["area", "address", "address_pfi", "scene", "roof_object", "roof_family", "weak_arms",
                                                "unmatched_arm_m", "image_supported_share", "scene_review"])
    writer.writeheader()
    writer.writerows(queue)
    args.queue.parent.mkdir(parents=True, exist_ok=True)
    atomic_text(args.queue, output.getvalue())
    print(json.dumps(counts, indent=2))
