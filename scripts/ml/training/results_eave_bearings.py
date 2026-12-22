"""Report the new route separately. Keep all earlier failures in the comparison."""

import csv
import io
import pickle
from collections import Counter, defaultdict

from . import extend_eave_bearings as frozen
from . import judge_eave_bearings as first
from .judge_eave_pivots import grade, judge
from .reserve_eave_bearings import INPUT, OUT, WORK, confirm, digest, read, seal

ITEMS = WORK / "side-checked.json"
REPORT = OUT / "side-scores.json"
CSV = OUT / "comparison.csv"


def main():
    lock = read(frozen.LOCK)["files"]
    confirm(lock)
    if frozen.signature() != lock:
        raise ValueError("Drift")
    rows = read(INPUT)["rows"] | read(frozen.test.EXTRA)
    outputs = read(frozen.PRED)
    bank = pickle.loads(frozen.BANK.read_bytes())
    labels = read(first.LABELS) | read(frozen.test.GOLD)
    previous = read(first.DETAIL)
    assert rows.keys() == bank.keys() == labels.keys() == outputs.keys()
    groups = defaultdict(list)
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(
        [
            "id",
            "source",
            "group",
            "before IoU",
            "after IoU",
            "before gap m",
            "after gap m",
            "new false addition",
            "new false cut",
            "new contact",
            "before missing m2",
            "after missing m2",
            "before excess m2",
            "after excess m2",
            "decision",
            "nearest proposal m",
            "first failure",
        ]
    )
    checked = {}
    changes = []
    reach = []
    for k, r in rows.items():
        z = grade(r, outputs[k], bank[k], labels[k], rows)
        group = z["group"]
        if k in previous:
            before = previous[k]
            z["drawings"]["trial"] = before["drawings"]["final"]
            z["values"]["trial"] = before["values"]["final"]
            if z["values"]["before"]["maxM"] > 0.35 and z["values"]["final"]["maxM"] > 0.35:
                if not z["passes"] and (before["passes"] or before["priorPasses"]):
                    z["firstFailure"] = "earlier options only"
                if z["passes"] and all(o["kind"] == "free" for o in z["passes"]):
                    z["firstFailure"] = "diagnostic only"
                if (
                    group == "edited"
                    and z["passes"]
                    and not (before["passes"] or before["priorPasses"])
                ):
                    reach.append(k)
        checked[k] = z
        groups[group].append(z)
        if group in ("challenge", "external", "previous"):
            groups["other"].append(z)
        if "alternate" in z:
            groups[group + "_photo"].append(dict(values=z["alternate"]))
        if group in ("archive", "held"):
            groups["prior_" + ("clean" if z["mode"] == "intact" else "damage")].append(z)
        if group == "new":
            groups["new_" + z["mode"]].append(z)
        b = z["values"]["before"]
        t = z["values"]["final"]
        if t["changed"]:
            changes.append(k)
        writer.writerow(
            [
                k,
                z["source"],
                group,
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
                z["reason"],
                z["closest"]["gap"] if z["closest"] else "",
                z["firstFailure"],
            ]
        )
    stats = {k: judge.summarize(v) for k, v in groups.items()}
    failures = Counter(z["firstFailure"] for z in groups["edited"])
    seal(ITEMS, checked)
    if not CSV.exists():
        CSV.write_bytes(table.getvalue().encode())
    if CSV.read_bytes() != table.getvalue().encode():
        raise ValueError("CSV drift")
    seal(
        REPORT,
        dict(
            stats=stats,
            changes=changes,
            reach=reach,
            failures=failures,
            items=digest(ITEMS),
            csv=digest(CSV),
            lock=digest(frozen.LOCK),
        ),
    )
    print(failures, changes, reach)
    for k in [
        "edited",
        "accepted",
        "prior_damage",
        "new",
        "other",
        "curve_canopy",
        "curve_setback",
    ]:
        print(
            k,
            [
                (n, z["misses"], z["falseAdd"], z["falseCut"], z["changed"], z["iou"])
                for n, z in stats[k].items()
                if n in ("before", "final", "diagnostic")
            ],
        )


if __name__ == "__main__":
    main()
