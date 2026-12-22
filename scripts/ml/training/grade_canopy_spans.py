"""One summary for all decisions. Comparison to the active and previous offline geometries."""

from collections import defaultdict

from shapely import Polygon

from . import compare_canopy_spans as compare
from . import final_canopy_spans as final
from .reserve_canopy_spans import INPUT, OUT, WORK, read, seal

ITEMS = WORK / "graded.json"
REPORT = OUT / "results.json"
first = compare.first


def assess():
    if final.signature() != read(final.LOCK)["files"]:
        raise ValueError("Unlocked")
    final.check()
    packet = read(INPUT)
    items = read(compare.RESULT)
    choices = read(final.FINAL)
    groups = defaultdict(list)
    world = packet["rows"]
    for mode in ("local", "archive"):
        for row in read(first.pred.collect.bank(mode)):
            key = row["key"]
            case = key + "/" + row["mode"]
            r = items[key if mode == "local" else case]
            near = first.others(world, world[key]) if mode == "local" else []
            z = choices[mode][case]
            shapes = z["drawings"]
            for name, base in [("values", "before"), ("increment", "previous")]:
                measured = first.judge.score(
                    dict(before=r["drawings"][base], **shapes), r["truth"], row["g"], near
                )
                r[name].update({k: measured[k] for k in shapes})
            r["drawings"].update(shapes)
            r["reason"] = z["reason"]
            r["eligible"] = z["eligible"]
            r["decisionScore"] = z["ranks"][0]["score"] if z["ranks"] else None
            r["passingEligible"] = sum(
                first.judge.measure(
                    Polygon(*row["start"]),
                    Polygon(*row["options"][j]["shape"]),
                    Polygon(*r["truth"]),
                    row["g"],
                )["maxM"]
                <= first.LIMIT
                for j in z["eligibleIndices"]
            )
            if r["priority"]:
                groups["multiple"].append(r)
            if mode == "local" and key in first.FOCUS:
                groups["focus"].append(r)
            groups[r["group"]].append(r)
    report = {}
    for name, rs in groups.items():

        def cases(test, rs=rs):
            return [r["key"] + "/" + r["mode"] for r in rs if test(r)]

        report[name] = dict(
            metrics=first.judge.summarize(rs),
            delta=first.judge.summarize([dict(values=r["increment"]) for r in rs]),
            roofs=len({r["key"] for r in rs}),
            eligible=cases(lambda r: r["eligible"]),
            passingEligible=cases(
                lambda r: r["values"]["previous"]["maxM"] > 0.35 and r["passingEligible"]
            ),
            changed=cases(lambda r: r["increment"]["final"]["changed"]),
        )
    return items, report


def main():
    data, report = assess()
    seal(ITEMS, data)
    seal(REPORT, report)
    for name, r in report.items():
        z = r["metrics"]["final"]
        print(name, len(r["eligible"]), len(r["changed"]), z["misses"], z["falseAdd"], z["iou"])


if __name__ == "__main__":
    main()
