"""Paired comparison against fixed human edits, controls and separately traced damage trials."""

from collections import defaultdict

from shapely import Polygon

from . import diagnose_roof_context as diag
from . import judge_level_contours as original
from . import judge_roof_context as judge
from . import predict_eave_intersections as frozen
from .reserve_eave_intersections import OUT, SPLIT, WORK, digest, prev, read, seal

ITEMS = WORK / "results.json"
TABLE = OUT / "comparison.json"


def options(z, opts, y):
    g = z["g"]
    p = Polygon(*z["drawings"]["before"])
    values = []
    for i, a in enumerate(opts):
        q = Polygon(*a["shape"])
        m = original.measure(p, q, y, g)
        values.append(dict(index=i, kind=a["kind"], **m))
    return values


def main():
    if read(frozen.LOCK)["files"] != frozen.signatures():
        raise ValueError("prediction drift")
    locked = read(frozen.PRED)
    base = {z["id"]: z for z in read(prev.WORK / "review.json")}
    labels = {z["id"]: z for z in read(prev.BASE / "check-levels.json")["rows"]}
    local = {z["id"]: z for z in read(prev.PREVIOUS / "items.json")[:190]}
    records = {z["code"]: z for z in read(prev.FIXED)}
    world = {r["code"]: Polygon(*r["drawings"]["before"]) for r in local.values()}
    target = read(SPLIT)["targets"]
    hist = defaultdict(list)
    results = {}
    cases = {}
    for section, fp in [("archive", frozen.s.HOLD), ("artificial", frozen.s.TEST)]:
        opts = {z["key"]: z["opts"] for z in read(fp)["rows"]}
        for key, r in locked[section].items():
            drawings = r["drawings"]
            k = r["id"]
            g = r["g"]
            near = []
            alt = None
            if section == "artificial":
                truth = labels[k][r["scope"]]
                group = "intact" if r["mode"] == "intact" else "damaged"
                title = k + " · " + r["scope"] + " · " + r["mode"]
                near = [
                    Polygon(*q["full"])
                    for j, q in labels.items()
                    if j != k and q["src"] == labels[k]["src"]
                ]
            else:
                b = base[k]
                group = b["group"]
                title = b["title"]
                truth = b["truth"]
                alt = b["alt"]
                if k in local:
                    a = local[k]
                    code = a["code"]
                    if a["drawings"]["before"] != drawings["before"]:
                        raise ValueError("starting drift " + k)
                    near = list(original.pred.neighbours(world[code], code, world, records))
                if group == "previous":
                    near = [
                        Polygon(*q["full"])
                        for j, q in labels.items()
                        if j != k and q["src"] == labels[k]["src"]
                    ]
            val = original.score(drawings, truth, g, near)
            if k in local and val["before"] != local[k]["values"]["before"]:
                raise ValueError("metric drift " + k)
            detail = options(r, opts[key], Polygon(*truth))
            viable = [z["index"] for z in detail if z["maxM"] <= 0.35]
            good = [
                z["index"]
                for z in detail
                if not (z["falseAdd"] or z["falseCut"])
                and z["iou"] > val["before"]["iou"]
                and z["maxM"] < val["before"]["maxM"]
            ]
            a = dict(
                key=key,
                id=k,
                group=group,
                title=title,
                truth=truth,
                alt=alt,
                g=g,
                values=val,
                drawings=drawings,
                picks=r["picks"],
                passing=viable,
                better=good,
                count=len(detail),
                near=len(near),
            )
            if alt:
                a["alternate"] = original.score(drawings, alt, g, near)
                hist[group + "_photo"].append(dict(values=a["alternate"]))
            results[key] = a
            hist[group].append(a)
            if group == "damaged":
                hist[r["mode"]].append(a)
            if k in target:
                hist["target"].append(a)
                spans = [diag.bounds(Polygon(*o["shape"]), Polygon(*truth), g) for o in opts[key]]
                canFit = any(s["kind"] != "different span" for s in spans)
                translated = any(s["kind"] == "translation fits" for s in spans)
                outcome = (
                    "passed"
                    if val["after"]["maxM"] <= 0.35
                    else "selection"
                    if viable
                    else "no attempt"
                    if not spans
                    else "span"
                    if not canFit
                    else "placement"
                    if translated
                    else "shape"
                )
                cases[k] = dict(
                    outcome=outcome,
                    count=len(detail),
                    wideEnough=canFit,
                    translated=translated,
                    passing=viable,
                    better=good,
                    chosen=r["picks"]["after"],
                    trials=detail,
                )
    if [
        len(hist[q]) for q in ("edited", "accepted", "target", "previous", "challenge", "external")
    ] != [56, 134, 27, 14, 21, 11]:
        raise ValueError("cohorts")
    stats = {k: judge.summarize(v) for k, v in hist.items()}
    meta = {
        k: dict(
            cases=len(v),
            alternatives=sum(z["count"] for z in v),
            passing=sum(bool(z["passing"]) for z in v),
            improving=sum(bool(z["better"]) for z in v),
            changed=[z["key"] for z in v if z["values"]["after"]["changed"]],
        )
        for k, v in hist.items()
        if "key" in v[0]
    }
    seal(ITEMS, results)
    seal(
        TABLE,
        dict(lock=digest(frozen.LOCK), items=digest(ITEMS), groups=stats, reach=meta, target=cases),
    )
    for k in [
        "target",
        "edited",
        "accepted",
        "previous",
        "challenge",
        "external",
        "damaged",
        "intact",
    ]:
        print(
            k,
            [
                (n, t["misses"], t["falseAdd"], t["falseCut"], t["iou"], t["changed"])
                for n, t in stats[k].items()
                if n != "geometry"
            ],
        )


if __name__ == "__main__":
    main()
