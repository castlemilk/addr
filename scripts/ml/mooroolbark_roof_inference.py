"""Run two roof prompts from one image encoding and reuse the result for all properties on that aerial."""

import argparse
import csv
import fcntl
import json
import time
from pathlib import Path

from PIL import Image
from shapely.geometry import mapping

from .fieldwork_review import sha_file
from .sam3 import DECODER_FILES, TEXT_FILES, VISION_FILES, Sam3TextSegmenter
from .scene_batch import signature
from .scene_training import atomic_json
from .segmentation import mask_to_polygons

POLICY = {
    "version": "mooroolbark-tile-roofs-v1",
    "prompts": ["house", "building roof"],
    "threshold": 0.40,
    "max_proposals": 128,
    "minimum_pixels": 80,
    "simplify_px": 0.9,
}


def weights(models):
    paths = [
        next((models / n for n in choices if (models / n).is_file()), None)
        for choices in (VISION_FILES, TEXT_FILES, DECODER_FILES, ["tokenizer.json"])
    ]
    if any(path is None for path in paths):
        raise FileNotFoundError(f"Incomplete SAM3 export at {models}")
    return {**{path.name: sha_file(path) for path in paths}, "input_size": 1008}


def infer(image, model):
    features = model.encode_image(image)
    structures = []
    for prompt in POLICY["prompts"]:
        proposals = model.proposals(
            features,
            prompt,
            image.size,
            threshold=POLICY["threshold"],
            max_proposals=POLICY["max_proposals"],
        )
        for proposal in proposals:
            for part in mask_to_polygons(
                proposal.mask,
                min_area_px=POLICY["minimum_pixels"],
                simplify_px=POLICY["simplify_px"],
            ):
                x0, y0, x1, y1 = part.bounds
                geom = mapping(part)
                structures.append(
                    {
                        "id": signature([prompt, geom])[:20],
                        "prompt": prompt,
                        "score": float(proposal.score),
                        "cut": min(x0, y0, image.width - x1, image.height - y1) <= 2,
                        "geometry": geom,
                    }
                )
    return structures


def run(queue, cache, models, batch=None):
    with queue.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if batch is not None:
        rows = [r for r in rows if int(r["batch"]) == batch]
    if not rows:
        raise ValueError("Empty pilot batch")
    sources = {}
    for row in rows:
        digest, path = row["original_sha256"], Path(row["original_photo"])
        sources.setdefault(digest, path)
        if sources[digest] != path and sha_file(path) != digest:
            raise ValueError(f"Conflicting photo identity for {row['address_pfi']}")
    cache.mkdir(parents=True, exist_ok=True)
    identity = weights(models)
    segmenter = None
    result = {}
    for digest, path in sources.items():
        if sha_file(path) != digest:
            raise ValueError(f"Original image has changed: {path}")
        provenance = {"photo": digest, "policy": POLICY, "weights": identity}
        key = signature(provenance)
        target = cache / f"{key}.json"
        with (cache / f"{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.exists():
                saved = json.loads(target.read_bytes())
                if saved["inputs"] != provenance or saved["prediction_sha256"] != signature(
                    saved["structures"]
                ):
                    raise ValueError(f"Invalid cached inference at {target}")
            else:
                if segmenter is None:
                    segmenter = Sam3TextSegmenter(models)
                    if segmenter.model_identity != identity:
                        raise ValueError("Loaded model differs from the recorded export")
                started = time.monotonic()
                with Image.open(path) as original:
                    img = original.convert("RGB")
                    shapes = infer(img, segmenter)
                saved = {
                    "inputs": provenance,
                    "size": list(img.size),
                    "structures": shapes,
                    "seconds": round(time.monotonic() - started, 3),
                    "prediction_sha256": signature(shapes),
                }
                atomic_json(target, saved)
            result[digest] = {"file": target.name, "checksum": sha_file(target)}
            print(
                f"{path.parent.name}: {len(saved['structures'])} masks, {saved['seconds']} s",
                flush=True,
            )
    atomic_json(cache / ("index.json" if batch is None else f"index-batch-{batch}.json"), result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--queue", required=True, type=Path)
    cli.add_argument("--cache", required=True, type=Path)
    cli.add_argument("--models", default=Path("scripts/ml/models/sam3"), type=Path)
    cli.add_argument("--batch", type=int)
    args = cli.parse_args()
    run(args.queue, args.cache, args.models, args.batch)
