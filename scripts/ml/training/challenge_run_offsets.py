"""Frozen evaluation inputs. Keep clean geometries and change types in a separate judge file."""

import numpy as np
from shapely import Polygon, box
from shapely.affinity import translate

from . import samples_run_offsets as sample
from .reserve_run_offsets import ARCHIVE, CACHE, PRIOR, SPLIT, WORK, digest, read, seal, verify

INPUTS = WORK / "inputs.json"
SYNTH = WORK / "artificial-truth.json"


def main():
    verify()
    roster = read(PRIOR / "split.json")["rows"]
    archive = read(SPLIT)["archive"]
    if digest(ARCHIVE) != read(SPLIT)["extras"]:
        raise ValueError("Source changed")
    inputs = {}
    notes = {}
    final = read(CACHE / "canopy.json")
    for row in read(CACHE / "challenge.json")["rows"]:
        k = row["id"]
        if roster[k]["role"] in ("train", "calibration") or row["key"] != k:
            raise ValueError(k)
        inputs[k] = dict(source=k, start=final[k]["shape"])
    if len(inputs) != 236:
        raise ValueError(len(inputs))

    def add(k, shape, g, level):
        for mode, q in sample.perturb(shape, g, k + level):
            key = "probe" + str(len(notes)).zfill(4)
            inputs[key] = dict(source=k, start=sample.dump(q))
            notes[key] = dict(source=k, scope=level, mode=mode, target=sample.dump(shape))

    parts = read(PRIOR.parent / "level-contours/check-levels.json")["rows"]
    for r in parts:
        k = r["id"]
        if roster[k]["role"] != "previous" or r["sha"] != roster[k]["sha"]:
            raise ValueError(k)
        for level in ("primary", "full"):
            y = Polygon(*r[level])
            if level == "full" and (y ^ Polygon(*r["primary"])).area * r["g"] ** 2 < 0.6:
                continue
            add(k, y, r["g"], level)
    for r in read(ARCHIVE)["cases"]:
        k = "A" + str(r["n"])
        if k not in archive:
            continue
        dx, dy = np.subtract(r["bounds"][:2], archive[k]["bounds"][:2])
        (item,) = r["annotations"]
        y = translate(Polygon(item["ring"], item["holes"]), dx, dy)
        x0, y0, x1, y1 = archive[k]["bounds"]
        if not y.is_valid or not box(0, 0, x1 - x0, y1 - y0).covers(y):
            raise ValueError(k)
        add(k, y, r["g"], "archive")
    seal(SYNTH, notes)
    seal(
        INPUTS,
        dict(
            rows=inputs,
            files={
                str(f): digest(f)
                for f in (
                    SPLIT,
                    sample.__file__,
                    __file__,
                    CACHE / "canopy.json",
                    PRIOR / "split.json",
                )
            },
        ),
    )
    print(len(inputs), len(notes), len(parts))


if __name__ == "__main__":
    main()
