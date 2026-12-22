"""Use the fixed Mooroolbark judge with the original map coordinates.

The extra region diagnostic checks support within a registered footprint.
It cannot certify a use, elevation or parcel boundary.
"""

from collections import Counter, defaultdict

import numpy as np
from shapely import Polygon
from shapely.affinity import translate
from shapely.ops import unary_union

from . import judge_level_contours as judge
from . import predict_surface_roles as pred
from .judge_eave_context import REFERENCE
from .offer_eave_context import others
from .reserve_surface_roles import OUT, PACKET, WORK, confirm, prev, read, seal

RESULTS = WORK / "scored.json"
STATS = OUT / "scores.json"


def diagnostic(row, z, y, g):
    y = translate(y, *(np.array(z["alignment"]["shiftM"]) / g))
    p = translate(Polygon(*row["start"]), *(np.array(z["alignment"]["shiftM"]) / g))
    b = [Polygon(*o["shape"]) for o in z["layers"]]
    core = b[0] if b else Polygon()
    remain = y - p
    membership = []
    owned = []
    for i, t in enumerate(b):
        layer = z["layers"][i]
        ratio = (y & t).area / t.area
        label = "inside" if ratio >= 0.65 else ("outside" if ratio <= 0.25 else "partial")
        attached = layer["affiliation"] == "attached"
        if i == 0 or attached:
            owned.append(t)
        membership.append(
            dict(
                portion=round(ratio, 4),
                truth=label,
                belongs=attached or not i,
                baseline=not i or layer["inside"] > 0.55,
                foundM2=round((remain & t).area * g * g, 3),
            )
        )

    def area(t):
        return round(t.area * g * g, 3)

    pool = unary_union(b)
    extra = pool - core
    return dict(
        instances=membership,
        missing=area(remain),
        underAnchor=area(remain & core),
        extraVisible=area(remain & extra),
        noRegion=area(remain - pool),
        selected=area((remain & unary_union(owned)) - core),
        isolated=sum(t["role"] == "attached" for t in z["surfaces"]),
        contested=area((unary_union(owned) - core) - y),
    )


def region_stats(items):
    nonprimary = [o for row in items for o in row["components"]["instances"][1:]]

    def count(label):
        return {
            k: sum(o["truth"] == k and o[label] for o in nonprimary)
            for k in ("inside", "outside", "partial")
        }

    return dict(
        total=len(nonprimary),
        scope=dict(Counter(o["truth"] for o in nonprimary)),
        map=count("baseline"),
        model=count("belongs"),
        withLayers=sum(row["components"]["isolated"] > 0 for row in items),
        areas={
            key: round(sum(row["components"][key] for row in items), 2)
            for key in (
                "missing",
                "underAnchor",
                "extraVisible",
                "noRegion",
                "selected",
                "contested",
            )
        },
    )


def evaluate():
    if read(pred.LOCK)["files"] != pred.signature():
        raise ValueError("Unlocked predictions")
    pred.check()
    confirm(read(pred.LOCK)["files"])
    past = read(prev.WORK / "scored.json")
    prediction = read(pred.PRED)
    rows = read(PACKET)["rows"]
    targets = read(REFERENCE)
    historic = read(prev.WORK / "predictions.json")
    priority = {
        k
        for k in rows
        if past[k]["result"] == "no passing shape" and len(historic[k]["layers"]) > 1
    }
    if len(priority) != 24 or prediction.keys() != rows.keys():
        raise ValueError("Changed benchmark")
    all_rows = {}
    groups = defaultdict(list)
    for k, row in rows.items():
        z = prediction[k]
        ref = targets[k]
        if ref["drawings"]["final"] != row["start"]:
            raise ValueError("Wrong parent")
        v = judge.score(
            dict(before=row["start"], attempt=z["attempt"], final=z["final"]),
            ref["truth"],
            row["g"],
            others(rows, row),
        )
        for name in ("maxM", "iou", "extra", "missing"):
            if v["before"][name] != ref["values"]["final"][name]:
                raise ValueError("Drift in judge")
        sheet = dict(
            group=ref["group"],
            name=past[k]["name"],
            priority=k in priority,
            truth=ref["truth"],
            values=v,
            components=diagnostic(row, z, Polygon(*ref["truth"]), row["g"]),
        )
        groups[ref["group"]].append(sheet)
        if sheet["priority"]:
            groups["multiple"].append(sheet)
        all_rows[k] = sheet
    assert {k: len(g) for k, g in groups.items()} == {"edited": 56, "accepted": 134, "multiple": 24}
    return all_rows, dict(
        metrics={k: judge.summarize(g) for k, g in groups.items()},
        components={k: region_stats(g) for k, g in groups.items()},
        changed={
            h: [k for k, t in all_rows.items() if t["values"][h]["changed"]]
            for h in ["attempt", "final"]
        },
    )


def main():
    scores, metrics = evaluate()
    seal(RESULTS, scores)
    seal(STATS, metrics)
    for k, v in metrics["metrics"].items():
        print(k, [(s, x["misses"], x["falseAdd"], x["iou"]) for s, x in v.items()])
    print(metrics["changed"])


if __name__ == "__main__":
    main()
