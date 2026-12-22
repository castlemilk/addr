"""Score only after prediction lock. Never feed the best available result into prediction."""

from collections import defaultdict

from shapely import Polygon

from . import judge_level_contours as judge
from . import predict_canopy_spans as pred
from .offer_eave_context import others
from .reserve_canopy_spans import INPUT, OUT, PARENT, WORK, confirm, old, read, seal
from .score_eave_routing import LIMIT

OLD = old.WORK / "review.json"
ITEMS = WORK / "review.json"
SCORES = OUT / "scores.json"
FOCUS = ("230", "231", "227", "233", "213")


def check():
    pred.check()
    if read(pred.LOCK)["files"] != pred.signature():
        raise ValueError("Incomplete prediction lock")
    confirm(read(PARENT)["files"])


def diagnose(r, truth, start):
    p = Polygon(*r["start"])
    y = Polygon(*truth)
    g = r["g"]
    valid = []
    for i, o in enumerate(r["options"]):
        q = Polygon(*o["shape"])
        z = judge.measure(p, q, y, g)
        valid.append(dict(index=i, kind=o["kind"], veto=o["veto"], **z))
    safe = [z for z in valid if not z["veto"]]
    useful = [
        z
        for z in safe
        if not (z["falseAdd"] or z["falseCut"])
        and z["iou"] > start["iou"]
        and z["maxM"] <= start["maxM"]
    ]
    return dict(
        total=len(valid),
        eligible=len(safe),
        passes=sum(z["maxM"] <= LIMIT for z in safe),
        rawPass=sum(z["maxM"] <= LIMIT for z in valid),
        bestGap=min(safe, key=lambda z: (z["maxM"], -z["iou"]), default=None),
        bestPartial=max(useful, key=lambda z: z["iou"], default=None),
        # An outward-only edit cannot remove these pre-existing map discrepancies.
        beyondM2=round((p - y.buffer(LIMIT / g)).area * g * g, 4),
    )


def assess():
    check()
    rows = read(INPUT)["rows"]
    old_rows = read(OLD)
    frozen = read(pred.PRED)
    groups = defaultdict(list)
    results = {}
    for mode in ("local", "archive"):
        for r in read(pred.collect.bank(mode)):
            k = r["key"]
            case = k + "/" + r["mode"]
            z = frozen[mode][case]
            if mode == "local":
                past = old_rows[k]
                truth = past["truth"]
                near = others(rows, rows[k])
                base = rows[k]["base"]
                group = past["group"]
                name = past["name"]
                priority = past["priority"]
            else:
                truth = r["truth"]
                near = []
                base = r["start"]
                group = r["role"] + "-" + r["mode"].rstrip("0123")
                name = k
                priority = False
            shapes = dict(before=base, previous=r["start"], **z["drawings"])
            v = judge.score(shapes, truth, r["g"], near)
            if mode == "local":
                for new, old_key in [("before", "before"), ("previous", "scope")]:
                    for field in ("maxM", "iou", "missing", "extra"):
                        if v[new][field] != past["values"][old_key][field]:
                            raise ValueError((k, field))
            diff = judge.score(dict(before=r["start"], **z["drawings"]), truth, r["g"], near)
            diagnostic = diagnose(r, truth, v["previous"])
            rec = dict(
                key=k,
                mode=r["mode"],
                group=group,
                name=name,
                priority=priority,
                truth=truth,
                values=v,
                increment=diff,
                options=diagnostic,
                drawings=shapes,
            )
            results[k if mode == "local" else case] = rec
            groups[group].append(rec)
            if priority:
                groups["multiple"].append(rec)
            if mode == "local" and k in FOCUS:
                groups["focus"].append(rec)
    assert all(
        len(groups[k]) == n for k, n in dict(edited=56, accepted=134, multiple=24, focus=5).items()
    )
    metrics = {}
    for k, rs in groups.items():
        misses = [r for r in rs if r["values"]["previous"]["maxM"] > LIMIT]
        metrics[k] = dict(
            roofs=len({r["key"] for r in rs}),
            total=judge.summarize(rs),
            delta=judge.summarize([dict(values=r["increment"]) for r in rs]),
            missed=len(misses),
            changed=[
                r["key"] + "/" + r["mode"] for r in rs if r["increment"]["combined"]["changed"]
            ],
            **{
                f: [r["key"] + "/" + r["mode"] for r in misses if r["options"][f]]
                for f in ("passes", "rawPass", "bestPartial")
            },
            beyond=[r["key"] + "/" + r["mode"] for r in misses if r["options"]["beyondM2"] > 0.012],
        )
    return results, metrics


def main():
    results, metrics = assess()
    seal(ITEMS, results)
    seal(SCORES, metrics)
    for k, m in metrics.items():
        print(
            k,
            m["roofs"],
            {j: (v["misses"], v["falseAdd"], v["iou"]) for j, v in m["total"].items()},
            len(m["passes"]),
            len(m["bestPartial"]),
        )


if __name__ == "__main__":
    main()
