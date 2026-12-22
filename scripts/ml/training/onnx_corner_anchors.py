"""Measure the app export on the same anonymous photo sample. No labels or matching here."""

from pathlib import Path

import numpy as np
from PIL import Image

from ..sam3 import Sam3TextSegmenter
from .sam_corner_anchors import WORK, digest


def main():
    save = WORK / "onnx"
    save.mkdir(exist_ok=True)
    engine = Sam3TextSegmenter(Path("scripts/ml/models/sam3"))
    for f in sorted((WORK / "panel").glob("*.png")):
        img = Image.open(f).convert("RGB")
        x = engine.encode_image(img)
        det = engine.proposals(x, "building roof", img.size, threshold=0.45)
        with (save / (digest(f) + ".npz")).open("xb") as z:
            np.savez_compressed(
                z,
                masks=np.array([p.mask for p in det], dtype=bool),
                scores=np.array([p.score for p in det]),
            )
        print(f.name, len(det))


if __name__ == "__main__":
    main()
