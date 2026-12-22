"""Calibrate a single break cost on the disjoint development roofs. Reuse the same trained fields."""

from pathlib import Path

import numpy as np
from shapely.geometry import shape

from .. import roof_straight_runs as model
from . import inputs_local_returns as src
from .reserve_local_returns import OUT as OLD
from .reserve_local_returns import WORK as HISTORY
from .reserve_local_returns import digest, read, save

OUT = OLD.parent / "straight-runs"
WORK = HISTORY.parent / "straight-runs"
FIT = OUT / "fit.json"
PARENT = OLD / "decision.json"
REFERENCE = "ea4e27c3718fe2b3321e4db45a16ae56bc206d410c453137e98697ffb3363193"
SIDES = ("full", "primary")


def verify():
    if digest(PARENT) != REFERENCE:
        raise ValueError("Parent changed")
    for path, h in read(PARENT)["files"].items():
        if digest(Path(path)) != h:
            raise ValueError(path)


def measure(bits, mark):
    return float(np.sum(bits & mark) / np.sum(bits | mark))


def raster(p, d):
    return model.mask(model.warp(p, d["matrix"]), d["prior"].shape) > 0


def examples():
    split = src.observations()
    labels = read(src.trainer.LABELS)["rows"]
    keep = set(r["code"] for r in split["calibration"])
    if len(keep) != 11 or any(
        row["code"] in keep for k in ["train", "local", "check"] for row in split[k]
    ):
        raise ValueError("Fold overlap")
    for r in split["calibration"]:
        mark = labels[r["code"]]
        if not mark["eligible"] or mark["role"] != "calibration":
            raise ValueError("Bad label")
        p, g, d = src.load_case(r)
        yield p, g, d, [raster(shape(mark[key]), d) for key in SIDES]


def sweep():
    rows = list(examples())
    result = []
    for price in [12, 20, 28, 36, 48]:
        values = []
        for p, g, d, targets in rows:
            for poly, target in zip(model.surfaces(p, g, d, price), targets, strict=True):
                values.append([measure(raster(poly, d), target), model.count(poly)])
        overlap, lines = np.mean(values, axis=0)
        result.append(dict(price=price, iou=float(overlap), lines=float(lines)))
    # Among fits within half an IoU point of best, choose the one requiring fewest turns.
    floor = max(v["iou"] for v in result) - 0.005
    win = min((v for v in result if v["iou"] >= floor), key=lambda v: (v["lines"], -v["iou"]))
    return dict(
        rows=len(rows),
        cohort=11,
        variants=result,
        price=win["price"],
        files={
            str(f): digest(f)
            for f in [
                Path(__file__),
                Path(model.__file__),
                src.trainer.FIT,
                src.INPUT,
                src.trainer.LABELS,
                PARENT,
            ]
        },
    )


def main():
    src.init()
    verify()
    result = sweep()
    save(FIT, result)
    print(result["variants"], result["price"])


if __name__ == "__main__":
    main()
