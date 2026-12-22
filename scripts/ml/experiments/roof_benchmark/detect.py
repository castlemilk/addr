"""Detect the roof nearest each coarse target and pool aerial features, without opening labels."""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import shapely
from PIL import Image
from shapely.geometry import Point, mapping, shape

from ...sam3 import Sam3TextSegmenter
from ...scene_batch import signature
from ...scene_experiment import digest, model_fingerprint
from ...scene_training import atomic_json
from ...segmentation import mask_to_polygons
from ...structure_kinds_signals import Embedder
from .cases import ROOT

PROMPTS = {"roof": "building roof", "building": "building"}


def candidates(proposals, size, gsd):
    w, h = size
    point = Point(w / 2, h / 2)
    radius = 8 / gsd
    found = []
    for p in proposals:
        if not np.any(
            p.mask[
                int(point.y - radius) : int(point.y + radius) + 1,
                int(point.x - radius) : int(point.x + radius) + 1,
            ]
        ):
            continue
        for poly in mask_to_polygons(p.mask, min_area_px=20 / gsd**2, simplify_px=0.3 / gsd):
            distance = point.distance(poly) * gsd
            if distance > 8:
                continue
            x0, y0, x1, y1 = poly.bounds
            clipped = min(x0, y0, w - x1, h - y1) < 2
            found.append(
                {
                    "geometry": mapping(poly),
                    "score": p.score,
                    "distance_m": distance,
                    "clipped": clipped,
                }
            )
    return sorted(found, key=lambda v: (v["clipped"], v["distance_m"], -v["score"]))


def dual_prompt(roof, building):
    if not roof or roof["clipped"]:
        return (
            (building, "building_fallback")
            if building and not building["clipped"]
            else (roof, "roof_only")
        )
    if not building or building["clipped"]:
        return roof, "roof_only"
    a, b = shape(roof["geometry"]), shape(building["geometry"])
    iou = a.intersection(b).area / a.union(b).area
    if (
        iou >= 0.65
        and building["score"] >= roof["score"] + 0.05
        and building["distance_m"] <= roof["distance_m"] + 0.5
    ):
        return building, "corroborated_building"
    return roof, "retained_roof"


def visual_features(fmap, obj, size, gsd):
    if obj is None:
        return None
    p = shape(obj["geometry"])
    mask = shapely.contains_xy(p, np.arange(size)[None, :] + 0.5, np.arange(size)[:, None] + 0.5)
    radius = round(8 / gsd)
    surround = (
        cv2.dilate(
            mask.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2),
        ).astype(bool)
        & ~mask
    )
    pooled = [Embedder.pool(fmap, m) for m in (mask, surround)]
    if any(v is None for v in pooled):
        return None
    geom = [
        np.log(p.area * gsd**2),
        p.area / p.minimum_rotated_rectangle.area,
        p.area / p.convex_hull.area,
        p.length**2 / (4 * np.pi * p.area),
    ]
    return {"shape": geom, "roof": pooled[0].tolist(), "context": pooled[1].tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chips", type=Path, default=ROOT / "chips")
    parser.add_argument("--out", type=Path, default=ROOT / "detections")
    parser.add_argument(
        "--stdin", action="store_true", help="Read completed image receipts as JSON lines"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ml = Path(__file__).resolve().parents[2]
    models = ml / "models/sam3"
    recipe = {
        "weights": model_fingerprint(models),
        "prompts": PROMPTS,
        "threshold": 0.4,
        "max_proposals": 80,
        "code": {
            p.name: digest(p)
            for p in [
                Path(__file__),
                ml / "sam3.py",
                ml / "segmentation.py",
                ml / "structure_kinds_signals.py",
            ]
        },
    }
    atomic_json(args.out / "recipe.json", recipe)
    engine = None
    with Path("data/scenes/.extraction.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        entries = (
            (json.loads(line) for line in sys.stdin if line.strip())
            if args.stdin
            else json.loads((args.chips / "inputs.json").read_text())
        )
        for entry in entries:
            path = args.chips / entry["image"]
            if digest(path) != entry["source_sha256"]:
                raise ValueError(f"Changed source image {path.name}")
            binding = signature([entry, recipe])
            dest = args.out / (entry["id"] + ".json")
            if dest.exists() and json.loads(dest.read_text())["binding"] == binding:
                continue
            if engine is None:
                engine = Sam3TextSegmenter(models, providers=["CPUExecutionProvider"])
            started = time.monotonic()
            with Image.open(path) as original:
                image = original.convert("RGB")
            features = engine.encode_image(image)
            selected = {}
            for name, prompt in PROMPTS.items():
                proposals = engine.proposals(
                    features, prompt, image.size, threshold=0.4, max_proposals=80
                )
                options = candidates(proposals, image.size, entry["gsd_m"])
                selected[name] = options[0] if options else None
            chosen, decision = dual_prompt(selected["roof"], selected["building"])
            selected["dual_prompt"] = chosen
            atomic_json(
                dest,
                {
                    "id": entry["id"],
                    "binding": binding,
                    "source_sha256": entry["source_sha256"],
                    "predictions": selected,
                    "decision": decision,
                    "features": visual_features(
                        features[0][0], chosen, image.width, entry["gsd_m"]
                    ),
                    "seconds": round(time.monotonic() - started, 2),
                },
            )
            print(entry["id"], decision, round(time.monotonic() - started, 1), flush=True)


if __name__ == "__main__":
    main()
