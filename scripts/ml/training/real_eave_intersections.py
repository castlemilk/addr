"""Collect real variations of a roof contour on development frames only. No prompt points from test roofs."""

import cv2
import numpy as np
from shapely import Point, Polygon

from ..roof_context import instances, iou
from . import samples_eave_intersections as s
from .reserve_eave_intersections import WORK, digest, prev, read, seal, windows

REAL = WORK / "actual.json"


def main():
    cv2.setNumThreads(1)
    query = {r["id"]: r for r in read(windows.WINDOWS)}
    rows = []
    for j, r in enumerate(s.development("train") + s.development("calibration")):
        k = r["id"]
        w = query[k]
        g = r["g"]
        if w["role"] not in ("train", "calibration") or w["sha"] != r["sha"]:
            raise ValueError(k)
        sc = s.frame(w)
        point = Point(w["point"])
        labels = [Polygon(*r[role]) for role in ("primary", "full")]
        inputs = []
        for name, f, offset in [
            ("wide", w["mask"], [0, 0]),
            ("close", prev.WORK / "focused" / (k + ".npz"), w["crop"][:2]),
        ]:
            with np.load(f) as z:
                if str(z["checkpoint"]) != prev.sam.WEIGHT:
                    raise ValueError(k)
                for o in instances(z["p0"], z["s0"], np.array(offset), g, name):
                    if o.clipped or o.poly.distance(point) * g > 2 or o.confidence < 0.33:
                        continue
                    if max(iou(o.poly, y) for y in labels) < 0.45:
                        continue
                    if all(iou(o.poly, q) < 0.985 for q, _ in inputs):
                        inputs.append((o.poly, name))
        for p, name in inputs[:4]:
            y = max(labels, key=lambda z: iou(p, z))
            opts = []
            for patch in s.geom.generate(p, sc, g):
                a = s.encode(patch)
                a.update(s.grade(p, patch.q, y, g))
                a["improvement"] = iou(patch.q, y) - iou(p, y)
                opts.append(a)
            rows.append(
                dict(
                    id=k,
                    mode=name,
                    role=w["role"],
                    start=s.dump(p),
                    truth=s.dump(y),
                    g=g,
                    opts=opts,
                    gap=p.hausdorff_distance(y) * g,
                )
            )
        if j % 20 == 0:
            print(j, len(rows))
    seal(
        REAL,
        dict(
            files={
                str(f): digest(f)
                for f in [s.DEV, __file__, windows.WINDOWS, s.__file__, s.geom.__file__]
            },
            rows=rows,
        ),
    )
    print(len(rows), sum(len(r["opts"]) for r in rows))


if __name__ == "__main__":
    main()
