"""Reserve the two unused corners on each of the previous southern ACT windows."""

import sys
from pathlib import Path
from unittest.mock import patch

from . import capture_roof_atlas as parent
from .capture_roof_atlas import digest, read

WORK = Path(".run/roof-model-loop/eave-pairs")
OUT = Path("docs/roof-model-loops/eave-pairs")
BASE = parent.OUT / "decision.json"
LOCK = "0377889de0f20654cc322af4ef6769be9f556370d8616bfbc7d6a9299aa1a5ac"


def verify():
    if digest(BASE) != LOCK:
        raise ValueError("Wrong parent")
    for f, h in read(BASE)["files"].items():
        if digest(f) != h:
            raise ValueError("Changed " + f)
    # Prior verifier checks pixel bounds, outer source, role, transform and hashes across all archives.
    old = read(parent.WORK / "catalog.json")
    new = read(WORK / "catalog.json")
    if set(old) & set(new) or len(new) != 48:
        raise ValueError("Transfer roster")
    parent.verify()
    windows = read(parent.prior.OUT / "catalog.json")
    areas = []
    for key, r in (windows | old | new).items():
        c = r["crop"]
        if key in new:
            o = windows[key[:-3]]
            if (
                r["role"] != "check"
                or any(o[z] != r[z] for z in ["transform", "source", "g", "role"])
                or digest(r["photo"]) != r["sha"]
            ):
                raise ValueError(key)
        x, dx, _, y, _, dy = r["transform"]
        x += dx * c["left"]
        y += dy * c["top"]
        box = x, y + dy * c["height"], x + dx * c["width"], y
        for a, b, u, v in areas:
            if min(u, box[2]) - max(a, box[0]) > 0.01 and min(v, box[3]) - max(b, box[1]) > 0.01:
                raise ValueError("Spatial overlap " + key)
        areas.append(box)


if __name__ == "__main__":
    verify()
    if "--select" in sys.argv:
        from . import select_eave_observer as select

        with patch.object(select, "WORK", WORK):
            select.main()
    else:
        with patch.object(parent.prior, "WORK", WORK):
            parent.prior.main()
