"""Run the same tests on the two locked stages. Alignment probes below are diagnosis only."""

from collections import defaultdict

import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from . import apply_canopy_spans as stage
from . import judge_canopy_spans as first
from .reserve_canopy_spans import INPUT, OUT, WORK, read, seal

RESULT = WORK / "comparison.json"
REPORT = OUT / "comparison.json"


def shift_probe(p, y, g):
    # Counterfactual only. Translating the outline to its reference is not a prediction.
    def f(dx, dy):
        q = translate(p, dx / g, dy / g)
        iou = (q & y).area / (q | y).area
        return iou, dx, dy

    best = f(0.0, 0.0)
    for radius, step in [(1.6, 0.2), (0.2, 0.04)]:
        _, a, b = best
        values = np.arange(-radius, radius + 0.0001, step)
        best = max(
            [best]
            + [
                f(float(a + i), float(b + j))
                for i in values
                for j in values
                if abs(a + i) <= 1.61 and abs(b + j) <= 1.61
            ]
        )
    score, dx, dy = best
    test = first.judge.measure(p, translate(p, dx / g, dy / g), y, g)
    return dict(dx=round(dx, 2), dy=round(dy, 2), iou=round(score, 6), gap=test["maxM"])


def assess():
    if stage.signature() != read(stage.LOCK)["files"]:
        raise ValueError("Unlocked output")
    stage.verify()
    initial, replay = first.assess()
    if initial != read(first.ITEMS) or replay != read(first.SCORES):
        raise ValueError("Changed first-stage comparison")
    frozen = read(stage.DRAW)
    packet = read(INPUT)
    world = packet["rows"]
    groups = defaultdict(list)
    for k, r in initial.items():
        local = r["mode"] == "local"
        key = r["key"]
        g = packet["photos"][key]["g"]
        near = first.others(world, world[key]) if local else []
        z = frozen["local" if local else "archive"][key + "/" + r["mode"]]
        r["drawings"].update(z["drawings"])
        r["values"].update(
            {
                k: v
                for k, v in first.judge.score(
                    dict(before=r["drawings"]["before"], **z["drawings"]), r["truth"], g, near
                ).items()
                if k != "before"
            }
        )
        r["increment"].update(
            {
                k: v
                for k, v in first.judge.score(
                    dict(before=r["drawings"]["previous"], **z["drawings"]), r["truth"], g, near
                ).items()
                if k != "before"
            }
        )
        r.update(available=z["available"], reason=z["reason"])
        if r["priority"]:
            r["shiftProbe"] = shift_probe(
                Polygon(*r["drawings"]["previous"]), Polygon(*r["truth"]), g
            )
            groups["multiple"].append(r)
        if local and key in first.FOCUS:
            groups["focus"].append(r)
        groups[r["group"]].append(r)
    results = {}
    for name, rs in groups.items():
        delta = first.judge.summarize([dict(values=r["increment"]) for r in rs])
        results[name] = dict(
            metrics=first.judge.summarize(rs),
            delta=delta,
            roofs=len({r["key"] for r in rs}),
            obstructed=[r["key"] + "/" + r["mode"] for r in rs if r["available"]],
            changed=[r["key"] + "/" + r["mode"] for r in rs if r["increment"]["routed"]["changed"]],
        )
    return initial, results


def main():
    data, report = assess()
    seal(RESULT, data)
    seal(REPORT, report)
    for name, r in report.items():
        z = r["metrics"]["routed"]
        print(name, len(r["obstructed"]), len(r["changed"]), z["misses"], z["falseAdd"], z["iou"])


if __name__ == "__main__":
    main()
