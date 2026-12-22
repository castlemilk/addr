"""Preview one roof in native image pixels. No references, Fieldwork writes or model promotion."""

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .capture_roof_decoder import CACHE, OUT, WEIGHT, digest, read

RUNTIME = Path("scripts/ml/training/.venv-sam3/bin/python")


def encode(photo, output):
    import torch

    from .sam3_mac import smoke_infer as sam

    if digest(sam.WEIGHTS) != WEIGHT:
        raise ValueError("Expected the pinned Meta SAM 3 encoder")
    sha = digest(photo)
    _, processor, _ = sam.load_torch_model(sam.WEIGHTS, "mps", "fp32")
    with torch.inference_mode(), Image.open(photo) as im:
        levels = processor.set_image(im.convert("RGB"))["backbone_out"]["backbone_fpn"]
        maps = {
            f"f{i}": torch.nn.functional.avg_pool2d(x, 2)[0].cpu().numpy().astype("float16")
            for i, x in enumerate(levels[-2:])
        }
    with output.open("xb") as f:
        np.savez(f, source=sha, encoder=WEIGHT, **maps)


def features(photo, sha, fresh):
    CACHE.mkdir(exist_ok=True, parents=True)
    target = CACHE / f"{sha}.npz"
    expected = read(OUT / "capture.json")["files"].get(str(target))
    if target.exists() and expected and digest(target) != expected:
        raise ValueError("Changed cached feature grid")
    if fresh or not target.exists() or not expected:
        with TemporaryDirectory(dir=CACHE) as folder:
            temp = Path(folder) / "captured.npz"
            subprocess.run(
                [
                    str(RUNTIME),
                    "-B",
                    "-m",
                    "scripts.ml.training.preview_roof_decoder",
                    "encode",
                    str(photo),
                    str(temp),
                ],
                check=True,
            )
            if digest(photo) != sha:
                raise ValueError("Image changed while encoding")
            if expected and digest(temp) != expected:
                raise ValueError("Encoder replay drift")
            if target.exists():
                if digest(temp) != digest(target):
                    raise ValueError("Cache does not match freshly encoded aerial")
            else:
                os.link(temp, target)


def polygon(ring, scale, size):
    from shapely.geometry import Polygon, box

    a = np.asarray(ring, dtype=float)
    if (
        a.ndim != 2
        or a.shape[1] != 2
        or len(a) < 3
        or not np.isfinite(a).all()
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("Provide the eave in original image pixels, with metres per pixel")
    p = Polygon(a)
    closed = np.asarray(p.exterior.coords)
    if (
        not p.is_valid
        or p.area < 4
        or not box(0, 0, size[0] - 1, size[1] - 1).covers(p)
        or np.min(np.linalg.norm(np.diff(closed, axis=0), axis=1)) < 1e-6
    ):
        raise ValueError("Invalid outline or points outside image")
    return p


def preview(photo, locator, output, fresh=False):
    import cv2
    import torch

    from . import infer_roof_decoder as full
    from . import project_roof_decoder as sides

    if output.exists():
        raise FileExistsError(output)
    req = read(locator)
    sha = digest(photo)
    if sha != req["sha256"]:
        raise ValueError("Locator is for another image")
    g = req["metresPerPixel"]
    with Image.open(photo) as im:
        p = polygon(req["ring"], g, im.size)
        rgb = np.array(im.convert("RGB"))
        size = im.size
    weights = {}
    for file in [full.fit.FIT, sides.OUT / "fit.json"]:
        for name, h in read(file)["files"].items():
            if name.endswith((".pt", ".npz")):
                if digest(name) != h:
                    raise ValueError("Model has changed")
                weights[name] = h
    features(photo, sha, fresh)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    surfaces = full.Engine().draw(rgb, p, g, sha)
    edges = sides.Engine().propose(p, rgb, g, sha)
    proposals = {}
    for name, (q, main, _) in surfaces.items():
        proposals[name] = dict(footprint=full.io.dump(q), main=full.io.dump(main))
    for name, pair in edges.items():
        q = sides.apply(p, size, g, pair, 0.0)
        proposals["straight_" + name] = dict(footprint=full.io.dump(q))
    full.save(
        output,
        dict(
            reviewOnly=True,
            trainingEligible=False,
            sha256=sha,
            metresPerPixel=g,
            encoder=WEIGHT,
            weights=weights,
            original=full.io.dump(p),
            proposals=proposals,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    actions = cli.add_subparsers(dest="action", required=True)
    for k in ["preview", "encode"]:
        a = actions.add_parser(k)
        a.add_argument("photo", type=Path)
        if k == "preview":
            a.add_argument("locator", type=Path)
            a.add_argument("--fresh", action="store_true")
        a.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.action == "encode":
        encode(args.photo, args.output)
    else:
        preview(args.photo, args.locator, args.output, args.fresh)
