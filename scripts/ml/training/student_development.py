"""Label only the network's separate decision-training and calibration sets."""

import numpy as np
from shapely import Polygon, from_wkt

from .student_photo_inputs import HEAD, bank, values
from .student_roof_data import WORK, digest, prev, read

DEV = (*HEAD, "validation")


def development(g):
    if g not in DEV:
        raise ValueError("This is not a development split")
    rows, x, codes = values(g)
    if g == "validation":
        refs = {(t, k): s for t, c, *_ in prev.manifest(g) for k, s in enumerate(prev.labels(t, c))}
    elif g == "wide-calibration":
        root = bank.WORK / g
        refs = {}
        for t, checks, *_ in read(root / "manifest.json")["tiles"]:
            path = root / (t + "-labels.json")
            if digest(path) != checks[2]:
                raise ValueError("Changed label")
            for i, s in enumerate(read(path)):
                refs[t, t + "-" + str(i)] = s
    else:
        refs = {str(i): s for i, s in enumerate(read(bank.SOURCE / (g + ".json"))["items"])}
    yy = []
    uids = []
    tiles = []
    for r in rows:
        if "position" not in r:
            continue
        t = refs[r["key"] if g == "calibration" else (r["tile"], r["key"])]
        if t["uid"] != r["uid"] or len(yy) != r["position"]:
            raise ValueError("Mismatched record")
        miss = from_wkt(t["reference"]).difference(from_wkt(r["p"]))
        q = Polygon(r["ring"])
        hit = miss.intersection(q).area
        yy.append(
            [
                hit / q.area,
                hit / max(miss.area, 0.00001),
                r["clearance"],
                int(r["baseline"] is not None),
                int(t["kind"] == "level"),
                hit * r["g"] ** 2,
            ]
        )
        uids.append(r["uid"])
        tiles.append(r["tile"])
    return dict(y=np.asarray(yy), x=x, uid=uids, tile=tiles, **codes)


def save():
    for g in DEV:
        z = development(g)
        y = z["y"]
        print(g, len(y), int((y[:, :2].min(1) >= 0.65).sum()), flush=True)
        np.savez(WORK / (g + "-dev.npz"), **z)


if __name__ == "__main__":
    save()
