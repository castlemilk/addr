"""Compare whole-site masks with an independent, centred 80 m view at native resolution."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

from PIL import Image
from shapely.affinity import translate
from shapely.geometry import mapping, shape

from ...sam3 import Sam3TextSegmenter
from ...scene_batch import signature
from ...scene_experiment import digest
from ...scene_training import atomic_json
from .cases import ROOT
from .detect import PROMPTS, candidates


def select(whole, zoom):
    # One vote per camera scale and prompt. A truncated native crop supplies no independent vote.
    entries = {**{k: whole.get(k) for k in PROMPTS}, **{"crop_" + k: v for k, v in zoom.items()}}
    valid = {k: shape(v["geometry"]) for k, v in entries.items() if v and not v["clipped"]}
    if not valid:
        return whole.get("dual_prompt"), "whole_fallback"

    def rank(k):
        obj = entries[k]
        other = [p for name, p in valid.items() if name.startswith("crop") != k.startswith("crop")]
        p = valid[k]
        agreement = max((p.intersection(q).area / p.union(q).area for q in other), default=0.0)
        # Cross-scale repeatability plus proximity to the supplied location and model confidence.
        return (
            agreement
            + 0.15 * obj["score"]
            - 0.07 * obj["distance_m"]
            + (0.012 if "roof" in k else 0)
        )

    chosen = max(valid, key=rank)
    return entries[chosen], chosen


def run(root):
    dest = root / "crop"
    dest.mkdir(exist_ok=True)
    entries = json.loads((root / "chips/inputs.json").read_text())
    weights = json.loads((root / "detections/recipe.json").read_text())["weights"]
    recipe = {
        "code": digest(Path(__file__)),
        "selector": digest(Path(__file__).with_name("detect.py")),
        "weights": weights,
        "width_m": 80,
    }
    engine = None
    with Path("data/scenes/.extraction.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for entry in entries:
            key = entry["id"]
            raw = json.loads((root / "detections" / (key + ".json")).read_text())
            binding = signature([entry, raw["binding"], recipe])
            out = dest / (key + ".json")
            if out.exists() and json.loads(out.read_text())["binding"] == binding:
                continue
            image_path = root / "chips" / entry["image"]
            if digest(image_path) != raw["source_sha256"]:
                raise ValueError("Source changed " + key)
            if engine is None:
                engine = Sam3TextSegmenter(
                    Path(__file__).resolve().parents[2] / "models/sam3",
                    providers=["CPUExecutionProvider"],
                )
            gsd = entry["gsd_m"]
            side = round(recipe["width_m"] / gsd)
            left = (entry["size"] - side) // 2
            with Image.open(image_path) as source:
                image = source.convert("RGB").crop((left, left, left + side, left + side))
            features = engine.encode_image(image)
            zoom = {}
            for prompt, text in PROMPTS.items():
                options = candidates(
                    engine.proposals(features, text, image.size, threshold=0.4, max_proposals=80),
                    image.size,
                    gsd,
                )
                option = options[0] if options else None
                if option:
                    option = {
                        **option,
                        "geometry": mapping(translate(shape(option["geometry"]), left, left)),
                    }
                zoom[prompt] = option
            best, reason = select(raw["predictions"], zoom)
            atomic_json(
                out,
                {
                    "id": key,
                    "binding": binding,
                    "source_sha256": raw["source_sha256"],
                    "crop": zoom,
                    "selected": best,
                    "decision": reason,
                },
            )
            print(key, reason, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    run(cli.parse_args().root)
