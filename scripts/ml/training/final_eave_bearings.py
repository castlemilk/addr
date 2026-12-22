"""Compare protected predictions and diagnostics without crediting withheld proposals."""

import csv
import io
from collections import Counter, defaultdict

from . import guard_eave_bearings as guard
from .judge_eave_pivots import judge
from .reserve_eave_bearings import OUT, WORK, confirm, digest, read, seal

REPORT = OUT / "final.json"
ITEMS = WORK / "retained.json"
CSV = OUT / "roofs.csv"


def main():
    lock = read(guard.LOCK)["files"]
    confirm(lock)
    if lock != guard.signature():
        raise ValueError("Unlocked")
    data = read(guard.engine.DETAIL)
    pred = read(guard.PRED)
    axes = read(guard.engine.prev.first.DETAIL)
    assert data.keys() == pred.keys()
    groups = defaultdict(list)
    changes = []
    veto = []
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(
        [
            "id",
            "source",
            "group",
            "status",
            "before IoU",
            "after IoU",
            "before gap m",
            "after gap m",
            "new false addition",
            "new false cut",
            "contact",
            "missing before m2",
            "missing after m2",
            "outside before m2",
            "outside after m2",
            "nearest draft IoU",
            "nearest draft gap m",
            "draft route",
            "held",
        ]
    )
    for k, v in data.items():
        group = v["group"]
        for stage in ["values", "drawings", "alternate"]:
            if stage not in v:
                continue
            z = v[stage]
            z["trial"] = z["final"]
            if k in axes:
                z["axes"] = axes[k][stage]["final"]
            if pred[k]["reason"] == "sharp return":
                z["final"] = z["before"]
        if pred[k]["reason"] == "sharp return":
            v["firstFailure"] = "sharp return" if v["values"]["before"]["maxM"] > 0.35 else "passed"
            veto.append(k)
        v["reason"] = pred[k]["reason"]
        v["picks"] = pred[k]["picks"]
        assert pred[k]["final"] == v["drawings"]["final"]
        groups[group].append(v)
        if group in ("challenge", "external", "previous"):
            groups["other"].append(v)
        if "alternate" in v:
            groups[group + "_photo"].append(dict(values=v["alternate"]))
        if group in ("archive", "held"):
            groups["prior_" + ("clean" if v["mode"] == "intact" else "damage")].append(v)
        if group in ("curve_canopy", "uneven_gap"):
            groups["gaps"].append(v)
        if group in ("curve_setback", "uneven_recess"):
            groups["returns"].append(v)
        b, t, d = [v["values"][i] for i in ["before", "final", "diagnostic"]]
        if t["changed"]:
            changes.append(k)
        writer.writerow(
            [
                k,
                v["source"],
                group,
                v["firstFailure"],
                b["iou"],
                t["iou"],
                b["maxM"],
                t["maxM"],
                t["falseAdd"],
                t["falseCut"],
                t["contact"],
                b["missing"],
                t["missing"],
                b["extra"],
                t["extra"],
                d["iou"],
                d["maxM"],
                v["bestRoute"],
                v["reason"],
            ]
        )
    stats = {k: judge.summarize(rows) for k, rows in groups.items()}
    failures = Counter(v["firstFailure"] for v in groups["edited"])
    seal(ITEMS, data)
    if not CSV.exists():
        CSV.write_bytes(stream.getvalue().encode())
    if CSV.read_bytes() != stream.getvalue().encode():
        raise ValueError("Table changed")
    seal(
        REPORT,
        dict(
            stats=stats,
            changes=changes,
            withheld=veto,
            failures=failures,
            items=digest(ITEMS),
            csv=digest(CSV),
            lock=digest(guard.LOCK),
        ),
    )
    print("Guard", veto)
    for k in ("edited", "accepted", "curve_canopy", "uneven_gap", "returns", "gaps"):
        print(
            k,
            [
                (n, z["misses"], z["falseAdd"], z["falseCut"], z["changed"], z["iou"])
                for n, z in stats[k].items()
                if n in ("before", "final")
            ],
        )


if __name__ == "__main__":
    main()
