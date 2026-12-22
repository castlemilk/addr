"""Judge only after the primary, conservative and comparison predictions are locked."""

import csv

from shapely import from_wkt

from .freeze_cover_contact import (
    GROUPS,
    LOCK,
    MODES,
    NAME,
    OUT,
    data,
    digest,
    jobs,
    parent,
    plan,
    read,
    verify,
    write,
)
from .reserve_cover_contact import ROOT, bank

COHORTS = {"new": [NAME], "previous": [parent.NAME], "earlier": parent.last.GROUPS}


def judge(group, archive):
    saved = read(OUT / (group + ".json"))
    old = plan(group)
    result = []
    for j in jobs(group):
        file = ROOT / (j[1] + "-labels.json")
        if digest(file) != j[2][2]:
            raise ValueError("Changed survey")
        src, near, _ = data.inputs(j)
        for a, t, b in zip(src, read(file), bank.load(j), strict=True):
            k = str(len(result))
            r = saved.get(k, {})
            uid = a["uid"]
            if not uid == t["uid"] == b["uid"] == r.get("uid", uid):
                raise ValueError("Wrong answer")
            p, truth = from_wkt(a["p"]), from_wkt(t["reference"])

            def measure(q, p=p, truth=truth, other=near[uid]):
                return parent.last.measure(p, truth, q, data.G, other)

            base = r.get("before") or old.get(k)
            row = dict(
                group=group,
                index=int(k),
                uid=uid,
                tile=j[1],
                kind=t["kind"],
                auto=r.get("automatic", False),
                question=r.get("question", False),
                withNeighbours=bool(near[uid]),
                candidate=bool(b["parts"]),
                before=measure(base),
                starting=measure(None),
            )
            if group != NAME and row["before"] != archive[group, int(k)]:
                raise ValueError(("Previous score changed", group, k))
            for mode in MODES[1:]:
                pick = r.get(mode)
                if pick and (base or not pick["review"] or pick["confirmed"]):
                    raise ValueError("Protected")
                row[mode] = measure(pick) if pick else row["before"]
                row[mode + "Use"] = pick["possibleUse"] if pick else ""
            missed = t["kind"] == "level" and not row["before"]["recovered"]
            hits = [i for i, q in enumerate(b["parts"]) if missed and measure(q)["recovered"]]
            row.update(viable=bool(hits), deferred=r.get("deferred", []))
            if missed and not row["contact"]["recovered"]:
                if not hits:
                    row["reason"] = "no matching proposal"
                elif base or "contact" in row["deferred"]:
                    row["reason"] = "prior decision"
                else:
                    reasons = [r["reasons"][i] for i in hits]
                    row["reason"] = "rank or threshold" if None in reasons else reasons[0]
            result.append(row)
    return result


def summarise(rows):
    summary = dict(
        buildings=len({r["uid"] for r in rows}),
        tiles=len({r["tile"] for r in rows}),
        trials=len(rows),
    )
    for mode in MODES:
        changes = [r for r in rows if r[mode] != r["before"]]
        level = [r[mode] for r in rows if r["kind"] == "level"]
        summary[mode] = dict(
            misses=sum(not s["recovered"] for s in level),
            false=sum(r[mode]["false"] for r in rows),
            intactFalse=sum(r[mode]["false"] for r in rows if r["kind"] == "intact"),
            iou=sum(s["iou"] for s in level) / len(level) if level else None,
            matched=sum(s["matchedM2"] for s in level),
            excess=sum(s["excessM2"] for s in level),
            outsideControls=sum(r[mode]["excessM2"] for r in rows if r["kind"] == "intact"),
            joins=sum(r[mode]["neighbour"] for r in rows),
            withMatch=sum(r["viable"] and not r[mode]["recovered"] for r in rows),
            changes=len(changes),
            newFalse=sum(r[mode]["false"] and not r["before"]["false"] for r in changes),
            lost=sum(r["before"]["recovered"] and not r[mode]["recovered"] for r in changes),
            lower=sum(r[mode]["iou"] + 1e-7 < r["before"]["iou"] for r in changes),
        )
    summary["omissions"] = sum(r["kind"] == "level" for r in rows)
    summary["intact"] = len(rows) - summary["omissions"]
    return summary


def score():
    verify()
    archive = {(r["group"], r["index"]): r["after"] for r in read(parent.CACHE / "scored.json")}
    all_rows = [r for g in GROUPS for r in judge(g, archive)]
    spec = read(OUT / "splits.json")["evaluation"]
    if len({(r["uid"], r["kind"]) for r in all_rows}) != len(all_rows) or any(
        sum(r["group"] == g for r in all_rows) != spec[g]["trials"] for g in GROUPS
    ):
        raise ValueError("Duplicate or missing trial")
    report = {"stamp": digest(LOCK)}
    for name, groups in COHORTS.items():
        rows = [r for r in all_rows if r["group"] in groups]
        report[name] = s = summarise(rows)
        print(name, s["buildings"], s["omissions"], flush=True)
        for m in MODES:
            print(m, s[m], flush=True)
    automatic = [
        {**r, **{m: r["before"] if r["auto"] else r["starting"] for m in MODES}}
        for r in all_rows
        if r["group"] == NAME
    ]
    report["newAutomatic"] = summarise(automatic)["before"]
    write(OUT / "report.json", report)

    def flat(row):
        return {
            **{k: v for k, v in row.items() if k not in (*MODES, "starting")},
            **{m + "_" + k: v for m in MODES for k, v in row[m].items()},
        }

    with (OUT / "scores.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(flat(dict(all_rows[0], reason=""))))
        writer.writeheader()
        writer.writerows(flat(r) for r in all_rows)


if __name__ == "__main__":
    score()
