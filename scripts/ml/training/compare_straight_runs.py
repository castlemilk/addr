"""Post-score diagnostic. Can simplifying the largest threshold contour alone do as well?"""

import cv2
import numpy as np
from shapely.geometry import shape

from . import replay_straight_runs as retained
from . import run_straight_runs as run
from .fit_straight_runs import OUT, SIDES, measure, model, raster, read, save, src


def simple(bitmap, budget):
    contours = cv2.findContours(
        bitmap.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    q = np.zeros_like(bitmap, "uint8")
    if not contours:
        return q > 0, 0
    ring = max(contours, key=cv2.contourArea)
    lo, hi = 0.0, float(max(bitmap.shape))
    nearest = ring
    for _ in range(18):
        mid = (lo + hi) / 2
        v = cv2.approxPolyDP(ring, mid, True)
        if len(v) > budget:
            lo = mid
        else:
            hi = mid
        if abs(len(v) - budget) < abs(len(nearest) - budget) and len(v) >= 3:
            nearest = v
    cv2.fillPoly(q, [nearest], 1)
    return q > 0, len(nearest)


def compare():
    labels = read(src.trainer.LABELS)["rows"]
    refs = {
        r["code"]: (k, src.source.poly(r["truth"]))
        for k in ["edited", "accepted"]
        for r in read(retained.scoring.DETAIL)[k]
    }
    values = {}
    for group in ["local", "check"]:
        frozen = (
            read(retained.PRED)
            if group == "local"
            else [t for t in read(run.OUTPUT) if t["group"] == group]
        )
        for row, r in zip(src.observations()[group], frozen, strict=True):
            if row["code"] != r["code"]:
                raise ValueError("Bad pair")
            if group == "check" and r["kind"] != "intact":
                continue
            code = r["code"]
            _, _, d = src.load_case(row)
            for i, name in enumerate(SIDES if group == "check" else ["full"]):
                if group == "local":
                    key, y = refs[code]
                    q = src.source.poly(r["preview"])
                else:
                    key, y = name, shape(labels[code][name])
                    q = src.source.poly(r["shapes"][name])
                target = raster(y, d)
                initial = d["field"][:, :, i] > 0.5
                light, n = simple(initial, model.count(q))
                values.setdefault(key, []).append(
                    [
                        measure(initial, target),
                        measure(light, target),
                        measure(raster(q, d), target),
                        n,
                        model.count(q),
                    ]
                )
    return {
        k: dict(
            n=len(v),
            raw=avg[0],
            simplify=avg[1],
            fitted=avg[2],
            simpleVertices=int(total[3]),
            fitVertices=int(total[4]),
        )
        for k, v in values.items()
        for avg, total in [(np.mean(v, axis=0).tolist(), np.sum(v, axis=0))]
    }


if __name__ == "__main__":
    src.init()
    stats = compare()
    path = OUT / "simplify.json"
    if not path.exists():
        save(path, stats)
    if read(path) != stats:
        raise ValueError("Changed diagnostics")
    print(stats)
