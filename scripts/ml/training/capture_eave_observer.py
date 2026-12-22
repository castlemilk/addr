"""Capture classification-free SAM 3 image maps and native building detections for the blind panel."""

from pathlib import Path

import numpy as np
from PIL import Image

from .sam_corner_anchors import WEIGHT, digest, read

WORK = Path(".run/roof-model-loop/eave-observer")
OUT = Path("docs/roof-model-loops/eave-observer")
PREV = OUT.parent / "roof-decoder"
BASE = "d766585e76aa50f0f38b9a7b60df0990c5969364bb7a0531cce4f6ae8fb9a136"


def verify():
    parent = PREV / "decision.json"
    if digest(parent) != BASE:
        raise ValueError("Wrong parent")
    for file, h in read(parent)["files"].items():
        if digest(file) != h:
            raise ValueError(file)


def main():
    import torch

    from .sam3_mac import smoke_infer as sam

    verify()
    if digest(sam.WEIGHTS) != WEIGHT:
        raise ValueError("Wrong SAM encoder")
    _, processor, _ = sam.load_torch_model(sam.WEIGHTS, "mps", "fp32")
    processor.confidence_threshold = 0.25
    (WORK / "features").mkdir(exist_ok=True)
    for k, r in sorted(read(WORK / "catalog.json").items(), reverse=True):
        key = r["sha"]
        if digest(r["photo"]) != key:
            raise ValueError(k)
        dest = WORK / "features" / (key + ".npz")
        if dest.exists():
            with np.load(dest) as data:
                if str(data["encoder"]) != WEIGHT or str(data["source"]) != key:
                    raise ValueError(k)
            continue
        with torch.inference_mode(), Image.open(r["photo"]) as im:
            state = processor.set_image(im.convert("RGB"))
            out = dict(source=key, encoder=WEIGHT)
            for j, x in enumerate(state["backbone_out"]["backbone_fpn"][-2:]):
                data = torch.nn.functional.avg_pool2d(x, 2)[0].cpu().numpy().astype(np.float16)
                if not np.isfinite(data).all():
                    raise ValueError(k)
                out[f"f{j}"] = data
            if r["role"] == "check":
                detected = processor.set_text_prompt(prompt="building roof", state=state)
                out["scores"] = detected["scores"].detach().float().cpu().numpy().reshape(-1)
                out["masks"] = np.packbits(
                    detected["masks"].detach().cpu().numpy()[:, 0].astype("uint8"), axis=2
                )
                del detected
            del state
        with dest.with_suffix(".part").open("wb") as f:
            np.savez(f, **out)
        dest.with_suffix(".part").rename(dest)
        print(k, len(out.get("scores", [])))


if __name__ == "__main__":
    main()
