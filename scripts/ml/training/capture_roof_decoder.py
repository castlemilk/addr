"""Extract native SAM 3 feature maps before the text matcher. No inference labels or SAM updates."""

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .sam_corner_anchors import WEIGHT, digest, images, read

WORK = Path(".run/roof-model-loop/roof-decoder")
OUT = Path("docs/roof-model-loops/roof-decoder")
PARENT = OUT.parent / "corner-anchors" / "decision.json"
CACHE = WORK / "features"


def verify():
    if digest(PARENT) != "36c87fdfb2618d79561e3fa780d50ceda4a4b294dd8edb93b0899ee897f6c085":
        raise ValueError("Wrong previous run")
    for k, h in read(PARENT)["files"].items():
        if digest(k) != h:
            raise ValueError(k)


def main():
    verify()
    import torch

    from .sam3_mac import smoke_infer as sam

    if digest(sam.WEIGHTS) != WEIGHT:
        raise ValueError("Unknown encoder")
    batch = dict(images())
    CACHE.mkdir(exist_ok=True)
    print("checked", len(batch), len(read(PARENT)["files"]))
    _, processor, _ = sam.load_torch_model(sam.WEIGHTS, "mps", "fp32")
    start = time.monotonic()
    files = {}
    for i, (sha, path) in enumerate(batch.items()):
        if digest(path) != sha:
            raise ValueError(path)
        target = CACHE / (sha + ".npz")
        if not target.exists():
            with torch.inference_mode(), Image.open(path) as im:
                levels = processor.set_image(im.convert("RGB"))["backbone_out"]["backbone_fpn"]
                if not i:
                    print([x.shape for x in levels])
                out = {}
                for j, x in enumerate(levels[-2:]):
                    y = torch.nn.functional.avg_pool2d(x, 2)[0].cpu().numpy()
                    if not np.isfinite(y).all():
                        raise ValueError(sha)
                    out[f"f{j}"] = y.astype(np.float16)
                with target.with_suffix(".part").open("xb") as f:
                    np.savez(f, source=sha, encoder=WEIGHT, **out)
                target.with_suffix(".part").rename(target)
                del levels, out, y, x
        with np.load(target) as z:
            if z["source"] != sha or z["encoder"] != WEIGHT:
                raise ValueError(path)
        files[str(target)] = digest(target)
        if i < 2 or i % 15 == 0 or i == len(batch) - 1:
            print(i + 1, round(time.monotonic() - start, 1), flush=True)
    record = dict(files=files, script=digest(__file__), encoder=WEIGHT)
    dest = OUT / "capture.json"
    if not dest.exists():
        with dest.open("x") as f:
            json.dump(record, f, sort_keys=True)
    if read(dest) != record:
        raise ValueError("capture changed")


if __name__ == "__main__":
    main()
