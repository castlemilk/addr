"""Join sealed final decisions to the earlier unmodified judge. Count missed opportunities once per roof."""

import csv
import io
from collections import Counter, defaultdict

from . import judge_eave_pivots as evaluator
from . import predict_eave_bearings as frozen
from .reserve_eave_bearings import INPUT, OUT, WORK, confirm, digest, parent, read, seal

DETAIL = WORK / "checked.json"
REPORT = OUT / "scores.json"
CSV = OUT / "items.csv"
LABELS = parent.WORK / "checked.json"


def main():
    frozen.check()
    lock = read(frozen.LOCK)["files"]
    confirm(lock)
    if frozen.signatures() != lock:
        raise ValueError("Judge lock mismatch")
    labels = read(LABELS)
    out = read(frozen.PRED)
    rows = read(INPUT)["rows"]
    a, b = frozen.bank()
    bank = {k: a[k] + b[k] for k in a}
    assert rows.keys() == labels.keys() == out.keys() == bank.keys()
    groups = defaultdict(list)
    checked = {}
    changed = []
    reach = []
    largest = []
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(
        [
            "id",
            "source",
            "group",
            "outcome",
            "decision",
            "before IoU",
            "after IoU",
            "gap before m",
            "gap after m",
            "false addition",
            "false cut",
            "new contact",
            "before missing m2",
            "after missing m2",
            "before excess m2",
            "after excess m2",
            "closest proposal gap m",
        ]
    )
    for k, r in rows.items():
        prev = labels[k]
        z = evaluator.grade(r, out[k], bank[k], prev, rows)
        v = z["values"]
        before, after = v["before"], v["final"]
        group = z["group"]
        if after["changed"]:
            changed.append(k)
        if group == "edited" and before["maxM"] > 0.35:
            largest.append((before["missing"], k))
            if z["passes"] and not prev["passes"]:
                reach.append(k)
            if not z["passes"] and prev["passes"]:
                z["firstFailure"] = "prior options only"
        z["priorPasses"] = len(prev["passes"])
        groups[group].append(z)
        if group in ("edited", "accepted"):
            groups["local"].append(z)
        if "alternate" in z:
            groups[group + "_photo"].append(dict(values=z["alternate"]))
        if "mode" in z:
            key = (
                "new_" + z["mode"]
                if group == "new"
                else "prior_" + ("clean" if z["mode"] == "intact" else "damage")
            )
            groups[key].append(z)
        if group in ("challenge", "external", "previous"):
            groups["other"].append(z)
        checked[k] = z
        writer.writerow(
            [
                k,
                z["source"],
                group,
                z["firstFailure"],
                z["reason"],
                before["iou"],
                after["iou"],
                before["maxM"],
                after["maxM"],
                after["falseAdd"],
                after["falseCut"],
                after["contact"],
                before["missing"],
                after["missing"],
                before["extra"],
                after["extra"],
                z["closest"]["gap"] if z["closest"] else "",
            ]
        )
    assert len(groups["edited"]) == 56 and len(groups["accepted"]) == 134
    stats = {k: evaluator.judge.summarize(v) for k, v in groups.items()}
    assert stats["edited"]["before"]["misses"] == 43
    failures = {
        k: dict(Counter(x["firstFailure"] for x in groups[k]))
        for k in ("edited", "new", "prior_damage")
    }
    seal(DETAIL, checked)
    if not CSV.exists():
        CSV.write_bytes(table.getvalue().encode())
    if CSV.read_bytes() != table.getvalue().encode():
        raise ValueError("Changed scores")
    seal(
        REPORT,
        dict(
            stats=stats,
            changed=changed,
            newReach=reach,
            largest=sorted(largest, reverse=True)[:8],
            failures=failures,
            lock=digest(frozen.LOCK),
            items=digest(DETAIL),
            csv=digest(CSV),
        ),
    )
    print(failures, reach)
    for k in ("edited", "accepted", "new", "prior_clean", "prior_damage", "other"):
        print(
            k,
            [
                (name, t["misses"], t["falseAdd"], t["falseCut"], t["changed"], t["iou"])
                for name, t in stats[k].items()
                if name in ("before", "final", "diagnostic")
            ],
        )
    print("Changed", [k for k in changed if k.isdigit()])


if __name__ == "__main__":
    main()
