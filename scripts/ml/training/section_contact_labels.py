"""Development labels for the previously frozen first-ranked proposals."""

import numpy as np
from shapely import Polygon, from_wkt

from .collect_contact_rows import load
from .section_contact_data import labels, manifest


def development(g):
    if g not in ("fit", "validation"):
        raise ValueError("Only the two development groups have training access")
    rows, z = load(g)
    refs = {(t, i): r for t, checks, *_ in manifest(g) for i, r in enumerate(labels(t, checks))}
    if len(refs) != len(rows):
        raise ValueError("Different reference frames")
    out = []
    for row in rows:
        target = refs[row["tile"], row["key"]]
        if target["uid"] != row["uid"]:
            raise ValueError("Unaligned reference")
        if row["j"] is None:
            continue
        assert row["position"] == len(out)
        part = Polygon(row["ring"])
        p = from_wkt(row["p"])
        missing = from_wkt(target["reference"]).difference(p)
        hit = missing.intersection(part).area
        out.append(
            [
                hit / part.area,
                hit / max(missing.area, 1e-4),
                row["clearance"],
                int(row["prior"] is not None),
                hit * row["g"] ** 2,
            ]
        )
    return z, np.array(out)
