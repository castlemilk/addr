"""Capture unthresholded spatial evidence from frozen local Meta SAM 3 on original Vicmap RGB."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("docs/roof-model-loops")
PARENT = ROOT / "straight-runs"
LOCAL = ROOT / "local-returns"
WORK = Path(".run/roof-model-loop/corner-anchors")
CACHE = WORK / "sam"
PROMPTS = ("building roof", "patio roof", "tree")
WEIGHT = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"


def read(f):
    return json.loads(Path(f).read_text())


def digest(f):
    with Path(f).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def images():
    from itertools import chain

    src = read(LOCAL / "split.json")["rows"]
    rows = read(LOCAL / "observations.json")["groups"]
    for r in chain.from_iterable(rows[g] for g in ("train", "calibration", "check", "local")):
        key = r["photo"]["sha256"]
        path = r["photo"].get("path")
        if not path:
            path = next(v["photo"] for v in src.values() if v["sha"] == key)
        yield key, Path(path)


def main():
    import torch

    from .sam3_mac import smoke_infer as sam

    CACHE.mkdir(exist_ok=True)
    if digest(sam.WEIGHTS) != WEIGHT:
        raise ValueError("Wrong SAM checkpoint")
    _, processor, load = sam.load_torch_model(sam.WEIGHTS, "mps", "fp32")
    processor.confidence_threshold = 0.12
    batch = dict(images())
    print("images", len(batch), "load", load)
    start = time.time()
    for i, (key, path) in enumerate(batch.items()):
        if digest(path) != key:
            raise ValueError(path)
        target = CACHE / (key + ".npz")
        if target.exists():
            with np.load(target) as a:
                if tuple(a["prompts"]) != PROMPTS or a["checkpoint"] != WEIGHT:
                    raise ValueError(target)
            continue
        with Image.open(path) as img:
            state = processor.set_image(img.convert("RGB"))
        out = dict(checkpoint=WEIGHT, prompts=PROMPTS)
        for j, name in enumerate(PROMPTS):
            processor.reset_all_prompts(state)
            z = processor.set_text_prompt(prompt=name, state=state)
            scores = z["scores"].detach().float().cpu().numpy().reshape(-1)
            indices = np.argsort(-scores)[:20]
            heat = z["masks_logits"].detach().cpu().numpy()[indices, 0]
            out[f"p{j}"] = np.rint(heat * 255).astype("uint8")
            out[f"s{j}"] = scores[indices]
        with target.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, **out)
        target.with_suffix(".part").rename(target)
        if i < 3 or i % 10 == 0 or i == len(batch) - 1:
            print(
                i + 1,
                round(time.time() - start, 1),
                [len(out[f"s{j}"]) for j in range(len(PROMPTS))],
            )
        del state, out, z
        if i % 24 == 0:
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
