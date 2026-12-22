"""Freeze training-only examples of the same surveyed folds seen under two native crop frames."""

import gzip
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import roof_line_continuity as model
from ..scene_training import atomic_json
from .check_fold_crop_stability import crop, move, same_shapes
from .continuity_cases import cases
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_roof_crests import bern_sets, jobs
from .train_line_continuity import REPORT, WORK


def area(job):
    cv2.setNumThreads(1)
    rows = []
    for uid, im, roof, g, refs, _ in cases(job):
        if (
            int.from_bytes(hashlib.sha256(uid.encode()).digest()[:4], "big") % 16
            or not roof.is_valid
        ):
            continue
        native = model.predict(im, roof, g)
        chip, local, offset = crop(im, roof, g, 2.0)
        fixed = move(model.predict(chip, local, g), offset)

        # Save both disagreements and stable controls with independent survey targets.
        def drawing(layer):
            return dict(lines=layer["lines"], apexes=layer["apexes"])

        rows.append(
            dict(
                id=uid,
                tile=job[0],
                gsd=g,
                nativeSize=im.size,
                bounds=[*map(int, offset), chip.width, chip.height],
                chipPixelsSha256=hashlib.sha256(chip.convert("RGB").tobytes()).hexdigest(),
                ring=np.asarray(roof.exterior.coords).tolist(),
                holes=[np.asarray(h.coords).tolist() for h in roof.interiors],
                surveyed=refs,
                native=drawing(native["reviewCrests"]),
                fixed=drawing(fixed["reviewCrests"]),
                reviewDiffers=not all(
                    same_shapes(native["reviewCrests"], fixed["reviewCrests"], field, coordinate)
                    for field, coordinate in (("lines", "points"), ("apexes", "point"))
                ),
            )
        )
    return rows


def build():
    batch = [j for j in jobs("train") if j[1] == "bern"]
    with ProcessPoolExecutor(5) as pool:
        rows = [r for group in pool.map(area, batch) for r in group]
    train = set(read(WORK / "fit.json")["trainingIds"])
    ids = {r["id"] for r in rows}
    if len(ids) != len(rows) or not ids <= train or not rows:
        raise ValueError("Only frozen Swiss training IDs are eligible")
    reg = read(model.REGISTRATION)
    out = REPORT / "crop-training-pairs.json.gz"
    tmp = out.with_suffix(".pending")
    tmp.write_bytes(
        gzip.compress(json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
    )
    os.replace(tmp, out)
    atomic_json(
        REPORT / "crop-training.json",
        dict(
            registrationSha256=digest(model.REGISTRATION),
            checkpointSha256=reg["checkpointSha256"],
            roofs=len(rows),
            different=sum(r["reviewDiffers"] for r in rows),
            file=out.name,
            sha256=digest(out),
            coordinates="Native pixels of the entire aerial. bounds contains left, top, width and height of the fixed-margin crop.",
            selection="Hash of Swiss training roof ID modulo 16 equals zero; both unchanged and changed review drawings included.",
            survey="2021 swissBUILDINGS3D roof faces",
            sources={k: bern_sets()[k][1] for k, _ in batch},
            surveyedFolds={k: sum(len(r["surveyed"][k]) for r in rows) for k in model.KINDS},
        ),
    )
    print(
        len(rows),
        "paired training roofs;",
        sum(r["reviewDiffers"] for r in rows),
        "different candidate drawings",
        flush=True,
    )


if __name__ == "__main__":
    build()
