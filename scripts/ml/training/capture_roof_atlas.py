"""Use the exact parent image encoder and selection rule on non-overlapping ACT windows."""

import sys
from pathlib import Path
from unittest.mock import patch

from . import capture_eave_observer as prior
from .sam_corner_anchors import digest, read

WORK = Path(".run/roof-model-loop/roof-atlas")
OUT = Path("docs/roof-model-loops/roof-atlas")
PARENT = prior.OUT / "decision.json"
BASE = "3914c865287aba64fdecfdedf815636a1502acf8540662c5137d1f0d2f5524c3"


def verify():
    if digest(PARENT) != BASE:
        raise ValueError("Unrecognized parent")
    for f, h in read(PARENT)["files"].items():
        if digest(f) != h:
            raise ValueError(f)
    inputs = read(WORK / "catalog.json")
    parents = read(prior.OUT / "catalog.json")
    seen = set()
    regions = []
    for key, r in (parents | inputs).items():
        c = r["crop"]
        if digest(r["photo"]) != r["sha"] or r["sha"] in seen:
            raise ValueError(key)
        seen.add(r["sha"])
        if key in inputs:
            old = parents[key[:-3]]
            if r["role"] != "check" or any(
                r[f] != old[f] for f in ["source", "transform", "g", "role"]
            ):
                raise ValueError(key)
        x, dx, _, y, _, dy = r["transform"]
        x += dx * c["left"]
        y += dy * c["top"]
        bounds = (x, y + dy * c["height"], x + dx * c["width"], y)
        for left, b, rr, t in regions:
            if (
                min(rr, bounds[2]) - max(left, bounds[0]) > 0.01
                and min(t, bounds[3]) - max(b, bounds[1]) > 0.01
            ):
                raise ValueError("Repeated area " + key)
        regions.append(bounds)
    if len(inputs) != 48 or len(seen) != 85:
        raise ValueError("Invalid input split")


def main():
    verify()
    if "--select" in sys.argv:
        from . import select_eave_observer as select

        with patch.object(select, "WORK", WORK):
            select.main()
    else:
        with patch.object(prior, "WORK", WORK):
            prior.main()


if __name__ == "__main__":
    main()
