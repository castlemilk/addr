"""Observe a new roof using the previous locator format. Label-free, no scene writes."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from . import preview_roof_decoder as preview
from .capture_eave_observer import WEIGHT, digest, read


def inspect(photo, locator, output, fresh=False):
    if output.exists():
        raise FileExistsError(output)
    req = read(locator)
    sha = digest(photo)
    if sha != req["sha256"]:
        raise ValueError("Locator is for another image")
    g = req["metresPerPixel"]
    with Image.open(photo) as im:
        roof = preview.polygon(req["ring"], g, im.size)
        rgb = np.array(im.convert("RGB"))
        size = im.size
    import cv2
    import torch

    from . import predict_eave_observer as p
    from . import shift_eave_observer as shift

    lock = read(p.LOCK)
    rules = read(p.RULES)
    align = read(shift.LOCK)
    if (
        digest(p.RULES) != lock["rules"]
        or align["parent"] != digest(p.LOCK)
        or digest(shift.__file__) != align["script"]
    ):
        raise ValueError("Changed rules")
    # The inference-only path checks only code and weights. No fitting data, references or score files.
    weights = {}
    for record in (lock, read(p.SIDE.OUT / "fit.json")):
        for f, h in record["files"].items():
            if f.endswith((".py", ".pt", "projection.npz")):
                if digest(f) != h:
                    raise ValueError(f)
                if not f.endswith(".py"):
                    weights[f] = h
    act = p.WORK / "features" / (sha + ".npz")
    if act.exists():
        if digest(act) != lock["files"].get(str(act)):
            raise ValueError("Unverified feature map")
        if fresh:
            import subprocess
            from tempfile import TemporaryDirectory

            with TemporaryDirectory(dir=p.WORK) as folder:
                tmp = Path(folder) / "map.npz"
                subprocess.run(
                    [
                        str(preview.RUNTIME),
                        "-B",
                        "-m",
                        "scripts.ml.training.preview_roof_decoder",
                        "encode",
                        str(photo),
                        str(tmp),
                    ],
                    check=True,
                )
                with np.load(tmp) as a, np.load(act) as b:
                    if any(
                        not np.array_equal(a[k], b[k]) for k in ("f0", "f1", "encoder", "source")
                    ):
                        raise ValueError("Feature drift")
    else:
        preview.features(photo, sha, fresh)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    engine = p.Observer()
    pairs, details = engine.infer(rgb, roof, g, sha, True)
    pairs["paired"] = p.combo(pairs, rules["paired"]["chosen"]["tolerance"])
    shapes = {"before": p.run.io.dump(roof)}
    stages = {}
    for tag, pair in pairs.items():
        for suffix, minimum in [("", 0.0), ("_auto", rules[tag]["chosen"]["floor"])]:
            q = p.run.apply(roof, size, g, pair, minimum)
            shapes[tag + suffix] = p.run.io.dump(q)
            stages[tag + suffix] = p.events.explain(roof, g, pair, minimum, size, q)
    vote = shift.shift_vote(details["sam"], details["rgb"])
    moved, reason = shift.apply(roof, size, g, vote, align["chosen"]["floor"])
    if digest(photo) != sha:
        raise ValueError("Photo changed")
    p.run.save(
        output,
        dict(
            schema="addr.eave-observer.v1",
            sha=sha,
            encoder=WEIGHT,
            weights=weights,
            calibration=lock["rules"],
            g=g,
            size=size,
            heads=details,
            drawings=shapes,
            stages=stages,
            shift=dict(vote=vote, status=reason, shape=p.run.io.dump(moved)),
            reviewOnly=True,
            trainingEligible=False,
        ),
    )
    print(
        output,
        "proposal",
        stages["sam"]["reason"],
        "final",
        stages["sam_auto"]["reason"],
        "shift",
        reason,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("photo", "locator", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--fresh", action="store_true", help="Re-encode and check against any cached map"
    )
    args = parser.parse_args()
    inspect(args.photo, args.locator, args.output, args.fresh)
