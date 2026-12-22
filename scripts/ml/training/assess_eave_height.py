"""Read exact footprints only after both assignments of levels have been sealed."""

from collections import Counter

import numpy as np
from shapely import Polygon

from . import layers_eave_height as run
from .reserve_eave_height import GROUPS, OUT, WORK, digest, prior, read, save
from .score_eave_routing import LIMIT, grade

REPORT = OUT / "levels.json"
CASES = WORK / "level-matches.json"


def targets(name):
    return GROUPS[name].data() if name in GROUPS else prior.inputs(name)


def one(q, ref):
    x = ref["input"]
    if q["code"] != x["id"] or q["sha"] != ref["reference"]["photo"]:
        raise ValueError("Wrong target")
    p = Polygon(x["eave"]["ring"], x["eave"]["holes"])
    if not p.is_valid or p.is_empty:
        raise ValueError("Invalid eligible input")
    top, full = prior.score.fit.truth(ref)
    low = full.difference(top)
    g = q["g"]
    values = {}
    for name in ["before", "after"]:
        v = q[name]
        draw = v.get("status") == "split" or v.get("route") == "split"
        upper, cover = prior.pieces(p, {**v, "status": "split" if draw else "review"})
        m = grade(p, upper, top, g)
        gain = cover.intersection(low).area
        values[name] = dict(
            split=draw,
            found=draw and gain >= 0.65 * max(low.area, cover.area),
            wrong=draw and gain < 0.65 * cover.area,
            covered=round(gain * g * g, 3),
            outside=round((cover.area - gain) * g * g, 3),
            **m,
        )
    return dict(
        code=q["code"],
        policy=ref["reference"]["policy"],
        route=q["after"]["route"],
        dark=q["after"].get("dark", 0) >= 0.40,
        values=values,
    )


def stats(items):
    result = dict(n=len(items), routes=dict(Counter(x["route"] for x in items)))
    for stage in ["before", "after"]:
        v = [r["values"][stage] for r in items]
        result[stage] = dict(
            misses=sum(z["maxM"] > LIMIT for z in v),
            iou=round(float(np.mean([z["iou"] for z in v])), 6),
            **{
                k: round(sum(z[k] for z in v), 3)
                for k in ("split", "found", "wrong", "covered", "outside")
            },
        )
    result["worse"] = sum(
        i["values"]["before"]["iou"] > i["values"]["after"]["iou"] for i in items
    )
    result["better"] = sum(
        i["values"]["before"]["iou"] < i["values"]["after"]["iou"] for i in items
    )
    return result


def evaluate():
    if read(run.LOCK) != run.signature():
        raise ValueError("Wrong prediction lock")
    detail = {}
    cohorts = {}
    for name, rows in read(run.FORECAST).items():
        bucket = []
        for row, ref in zip(rows, targets(name), strict=True):
            if ref["reference"]["policy"] in ("intact", "separate"):
                bucket.append(one(row, ref))
        detail[name] = bucket
        cohorts[name] = dict(total=len(rows), review=len(rows) - len(bucket))
    for key in ["replay", "separateSheets"]:
        records = [
            z
            for name, batch in detail.items()
            if (name in GROUPS) == (key == "separateSheets")
            for z in batch
        ]
        cohorts[key] = {
            s: stats([x for x in records if x["policy"] == s]) for s in ("intact", "separate")
        }
        dark = [z for z in records if z["dark"]]
        if dark:
            cohorts[key]["dark"] = stats(dark)
    return cohorts, detail


def main():
    metrics, detail = evaluate()
    save(CASES, detail)
    save(REPORT, dict(predictions=digest(run.LOCK), metrics=metrics, records=digest(CASES)))
    print(metrics["separateSheets"])


if __name__ == "__main__":
    main()
