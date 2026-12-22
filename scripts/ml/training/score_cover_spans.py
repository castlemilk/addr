"""Paired scorer for the sealed span trial. Held-out labels enter here only."""

import csv
from collections import Counter

import numpy as np
from shapely import from_wkt

from .freeze_cover_spans import GROUPS, LOCK, TRACKS, collect, model, verify
from .reserve_cover_spans import NAME, OUT, REPLAY, ROOT, data, digest, jobs, old, read, write


def judge(group):
    saved = read(OUT / (group + ".json"))
    rows = []
    for j in jobs(group):
        f = ROOT / (j[1] + "-labels.json")
        if digest(f) != j[2][2]:
            raise ValueError("Changed survey")
        src, near, _ = data.inputs(j)
        for a, t, raw in zip(src, read(f), collect.load(j), strict=True):
            index = len(rows)
            entry = saved[index]
            uid = a["uid"]
            if not (
                uid == entry["uid"] == t["uid"] == raw["uid"]
                and a["tile"] == entry["tile"]
                and a["sha"] == raw["sha"]
            ):
                raise ValueError("Different roof or crop")
            p = from_wkt(a["p"])
            ref = from_wkt(t["reference"])

            def measure(q, p=p, ref=ref, others=near[uid]):
                return old.parent.last.measure(p, ref, q, data.G, others)

            level = t["kind"] == "level"
            initial = measure(None)
            before = measure(entry["prior"])
            result = dict(
                uid=uid,
                group=group,
                tile=j[1],
                index=index,
                kind=t["kind"],
                previousClass="",
                registered=entry["registered"],
                auto=entry["auto"],
                neighbours=len(near[uid]),
                original=initial,
            )
            for mode in TRACKS:
                action = entry["actions"][mode]
                result[mode] = (
                    measure(entry[mode])
                    if action == "add"
                    else initial
                    if action == "gap"
                    else before
                )
                result[mode + "Action"] = action
            opts = raw["options"]
            scores = entry["scores"]
            if len(opts) != len(scores):
                raise ValueError("Missing scores")
            valid = [i for i, q in enumerate(opts) if model.eligible(q)]
            ranked = sorted(valid, key=lambda i: -scores[i])
            matches = [i for i, q in enumerate(opts) if level and measure(q)["recovered"]]
            safe = [i for i in ranked if i in matches]
            picked = next((i for i in safe if model.supported(opts[i])), None)
            result.update(
                proposals=len(opts),
                matches=len(matches),
                eligible=len(safe),
                rank=ranked.index(safe[0]) + 1 if safe else 0,
                top=ranked[0] if ranked else None,
                diagnostic=safe[0] if safe else matches[0] if matches else None,
                reason="",
            )
            if level and not result["combined"]["recovered"]:
                if not matches:
                    why = "wrong shape" if opts else "no proposal"
                elif not safe:
                    why = "clearance or continuity"
                elif not entry["released"]:
                    why = "prior decision"
                elif picked is None:
                    why = "weak support"
                elif result["combinedAction"] == "add":
                    why = "wrong selection"
                else:
                    why = "score or conflict"
                result["reason"] = why
            rows.append(result)
    if len(rows) != len(saved) or len({(r["uid"], r["kind"]) for r in rows}) != len(rows):
        raise ValueError("Incomplete cohort")
    return rows


def summary(rows):
    level = [r for r in rows if r["kind"] == "level"]
    report = dict(
        buildings=len({r["uid"] for r in rows}),
        tiles=len({r["tile"] for r in rows}),
        intact=len(rows) - len(level),
        omissions=len(level),
        registered=sum(r["registered"] for r in rows),
        matches=sum(r["matches"] > 0 for r in level),
        eligible=sum(r["eligible"] > 0 for r in level),
        first=sum(r["rank"] == 1 for r in level),
        reasons=Counter(r["reason"] for r in rows if r["reason"]),
    )
    for m in TRACKS:
        arrived = [r for r in rows if r[m + "Action"] == "add"]
        removed = [r for r in rows if r[m + "Action"] == "gap"]
        report[m] = dict(
            misses=sum(not r[m]["recovered"] for r in level),
            false=sum(r[m]["false"] for r in rows),
            joins=sum(r[m]["neighbour"] for r in rows),
            intactFalse=sum(r[m]["false"] for r in rows if r["kind"] == "intact"),
            iou=float(np.mean([r[m]["iou"] for r in level])) if level else None,
            missingM2=sum(r[m]["missingM2"] for r in level),
            excessM2=sum(r[m]["excessM2"] for r in rows),
            additions=len(arrived),
            withheld=len(removed),
            recovered=sum(r[m]["recovered"] for r in arrived),
            newFalse=sum(r[m]["false"] for r in arrived),
            prevented=sum(r["before"]["false"] for r in removed),
            lost=sum(r["before"]["recovered"] for r in removed),
            worse=sum(r["before"]["iou"] > r[m]["iou"] + 1e-6 for r in rows),
        )
    for m in ("before", "combined"):
        auto = [r[m] if r["auto"] else r["original"] for r in rows]
        focus = [q for q, r in zip(auto, rows, strict=True) if r["kind"] == "level"]
        report[m + "Automatic"] = dict(
            misses=sum(not q["recovered"] for q in focus),
            false=sum(q["false"] for q in auto),
            iou=float(np.mean([q["iou"] for q in focus])) if focus else None,
        )
    return report


def old_rows():
    with (old.OUT / "scores.csv").open() as source:
        return [r for r in csv.DictReader(source) if r["group"] == REPLAY]


def pair(rows):
    for r, t in zip(rows, old_rows(), strict=True):
        if r["uid"] != t["uid"] or any(
            str(v) != t["before_" + k] for k, v in r["before"].items()
        ):
            raise ValueError(("Different parent", r["uid"]))
        r["previousClass"] = ""
        if t["reason"] == "no matching proposal":
            r["previousClass"] = "wrong" if t["candidate"] == "True" else "missing"
        elif t["reason"]:
            r["previousClass"] = "viable"


def check(groups):
    reasons = []
    for g, values in groups.items():
        before, after = values["before"], values["combined"]
        if g == NAME and after["misses"] >= before["misses"]:
            reasons.append("no fresh gain in recoveries")
        for key in ("lost", "newFalse", "joins", "worse"):
            if after[key]:
                reasons.append(f"{g} {key} {after[key]}")
        if after["iou"] < before["iou"]:
            reasons.append(g + " overlap fell")
    return reasons


def flatten(r):
    return {
        **{k: v for k, v in r.items() if k not in (*TRACKS, "original")},
        **{m + "_" + k: v for m in TRACKS for k, v in r[m].items()},
    }


def score():
    verify()
    by = {g: judge(g) for g in GROUPS}
    pair(by[REPLAY])
    if len({a["uid"] for a in by[REPLAY]}) + len({a["uid"] for a in by[NAME]}) != len(
        {a["uid"] for rows in by.values() for a in rows}
    ):
        raise ValueError("Reused building")
    groups = {g: summary(v) for g, v in by.items()}
    targets = {
        key: summary([r for r in by[REPLAY] if r["previousClass"] == key])
        for key in ("missing", "wrong", "viable")
    }
    if [v["omissions"] for v in targets.values()] != [23, 10, 10]:
        raise ValueError("Different known cases")
    result = dict(stamp=digest(LOCK), groups=groups, known=targets, hold=check(groups))
    return result, [flatten(r) for rows in by.values() for r in rows]


def output():
    result, rows = score()
    for g, v in {**result["groups"], **result["known"]}.items():
        print(
            g,
            "omissions",
            v["omissions"],
            "fits",
            v["matches"],
            "clear",
            v["eligible"],
            "first",
            v["first"],
            v["reasons"],
        )
        for m in TRACKS:
            a = v[m]
            print(
                m,
                a["misses"],
                a["false"],
                round(100 * a["iou"], 3),
                a["newFalse"],
                a["lost"],
                a["recovered"],
                a["withheld"],
            )
    print("Hold reasons", result["hold"])
    dest = OUT / "results.json"
    path = OUT / "scores.csv"
    if dest.exists():
        if read(dest) != result:
            raise ValueError("Changed outcome")
        with path.open() as f:
            for r, b in zip(rows, csv.DictReader(f), strict=True):
                if {k: str(v) if v is not None else "" for k, v in r.items()} != b:
                    raise ValueError("Changed table")
        print("Verified", len(rows), "rows")
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    write(dest, result)


if __name__ == "__main__":
    output()
