"""Score the locked proposals against separate surveys and the saved local edits."""

import csv
from collections import Counter
from contextlib import nullcontext

from shapely import Polygon, from_wkt

from . import outer_wall_roofs as outer
from .freeze_join_review import (
    CACHE,
    DEST,
    GROUPS,
    OUT,
    SETS,
    G,
    active,
    base,
    digest,
    inputs,
    parent,
    read,
    signature,
    src,
    write,
)
from .judge_return_drawings import last, measure, summarise, targets

MODES = ("before", "earlier", "primary", "proposed", "wide")


def check():
    lock = read(OUT / "sealed.json")
    if signature() != lock["lock"] or lock["local"] != digest(OUT / "predictions.json"):
        raise ValueError("Run changed")
    for g, r in lock["results"].items():
        for key in r:
            if digest((OUT if key == "drawings" else CACHE) / (g + "-" + key + ".json")) != r[key]:
                raise ValueError("Changed drawings or evidence")


def case_audit(bank, p, ref, d):
    target = ref.difference(p)
    indices = []
    for k, b in enumerate(bank):
        q = Polygon(b["ring"])
        if q.intersection(target).area >= 0.65 * max(q.area, target.area):
            indices.append(k)
    order = d["order"]
    best = next((i for i, j in enumerate(order, 1) if j in indices), None)
    return dict(
        hasMatch=bool(indices), rank=best, seen=any(j in indices for j, _, _ in d["scores"])
    )


def judge(g):
    baseline = base(g)
    old = read(parent.CACHE / (g + "-scores.json")) if g not in GROUPS else None
    drawings = read(OUT / (g + "-drawings.json"))
    diag = read(CACHE / (g + "-rank.json"))
    shadows = read(CACHE / (g + "-shadow.json"))
    records = []
    checks = []
    with outer.active() if g == outer.NAME else nullcontext(), active(g):
        refs = iter(targets(g))
        i = 0
        for job, (t, entries, _, _) in zip(src.jobs(g), inputs(DEST / g), strict=True):
            if job[1] != t:
                raise ValueError("Different tile")
            bank = src.collected(job) if diag else [None] * len(entries)
            for a, raw in zip(entries, bank, strict=True):
                k = str(i)
                b = baseline[i]
                truth, near = next(refs)
                uid = truth["uid"]
                kind = truth["kind"]
                r = drawings.get(k, {})
                if a["uid"] != uid or (r and uid != r["uid"]):
                    raise ValueError("Different building")
                p = from_wkt(a["p"])
                ref = from_wkt(truth["reference"])
                row = dict(
                    uid=uid,
                    id=uid[3:11] + ("-C" if kind == "intact" else ""),
                    index=i,
                    tile=t,
                    group=g,
                    kind=kind,
                    deferred=b["action"],
                    withNeighbours=bool(near),
                    candidate=bool(a["q"]),
                    separate=bool(b.get("separate")),
                )
                for mode in MODES:
                    item = r.get("proposed" if mode == "primary" else mode)
                    if mode == "primary" and item and item.get("corroborated"):
                        item = None
                    if item:
                        if b["pick"] or any(
                            Polygon(item["part"]).distance(o) * G <= 1.25 for o in near
                        ):
                            raise ValueError("Changed existing decision or too close")
                    row[mode] = measure(p, ref, b["pick"] or item, G, near)
                    if row[mode]["neighbour"]:
                        raise ValueError("Mapped join")
                if old and (old[i]["uid"] != uid or old[i]["before"] != row["before"]):
                    raise ValueError("Previous metrics changed")
                if kind == "level" and k in diag:
                    row["audit"] = case_audit(raw["bank"], p, ref, diag[k])
                    if (
                        g == "wall"
                        and old[i]["audit"]["matches"]
                        and not row["before"]["recovered"]
                    ):
                        row["skip"] = old[i]["audit"]["reason"]
                for h in shadows.get(k, []):
                    q = dict(
                        id=row["id"],
                        uid=uid,
                        index=i,
                        tile=t,
                        group=g,
                        kind=kind,
                        mode=h["mode"],
                        adjusted=bool(h["after"]),
                        shortlist=h["applied"],
                    )
                    q["before"] = measure(p, ref, h["before"], G, near)
                    q["after"] = measure(p, ref, h["after"] or h["before"], G, near)
                    checks.append(q)
                records.append(row)
                i += 1
        if i != len(baseline) or next(refs, None):
            raise ValueError("Incomplete")
    return records, checks


def summary(rows):
    return {t: summarise(rows, t, MODES, False) for t in ("level", "intact")}


def shadow_summary(rows):
    a = [r for r in rows if r["adjusted"]]
    return dict(
        n=len(rows),
        adjusted=len(a),
        good=sum(r["after"]["iou"] > r["before"]["iou"] + 1e-6 for r in a),
        bad=sum(r["after"]["iou"] < r["before"]["iou"] - 1e-6 for r in a),
        lost=sum(r["before"]["recovered"] and not r["after"]["recovered"] for r in a),
        gained=sum(not r["before"]["recovered"] and r["after"]["recovered"] for r in a),
        areaReduction=sum(r["before"]["excessM2"] - r["after"]["excessM2"] for r in a),
        missingIncrease=sum(r["after"]["missingM2"] - r["before"]["missingM2"] for r in a),
    )


def score():
    check()
    last.base.score(OUT, parent.OUT)
    local = read(OUT / "local.json")
    if len(local["scores"]) != 190 or any(
        s["metrics"]["prior"] != s["metrics"]["new"] for s in local["scores"]
    ):
        raise ValueError("Protected local changes")
    rows = []
    shadows = []
    for g in SETS:
        a, d = judge(g)
        rows += a
        shadows += d
        write(CACHE / (g + "-results.json"), a)
    skipped = [r for r in rows if r.get("skip")]
    if len(skipped) != 21:
        raise ValueError("Original queue changed")
    write(OUT / "21.json", skipped)
    write(CACHE / "shadows.json", shadows)
    report = dict(frozen=digest(OUT / "sealed.json"), local=local["stats"])
    for name, groups in dict(
        fresh=GROUPS,
        first=[GROUPS[0]],
        second=[GROUPS[1]],
        wall=["wall"],
        outer=["outer"],
        oblique=["oblique"],
        historical=["trial", "confirm"],
        previous=["wall", "outer", "oblique", "trial", "confirm"],
    ).items():
        results = summary([r for r in rows if r["group"] in groups])
        report[name] = results
        print(
            name,
            [
                (
                    k,
                    results["level"][k]["misses"],
                    results["level"][k]["false"],
                    results["intact"][k]["false"],
                    round(results["level"][k]["iou"] * 100, 2),
                )
                for k in MODES
            ],
        )
    report["shadow"] = {}
    for label, groups in (("fresh", GROUPS), ("archive", src.KNOWN)):
        for mode in ("step", "front"):
            for kind in ("level", "intact"):
                cases = [
                    r
                    for r in shadows
                    if r["group"] in groups and r["kind"] == kind and r["mode"] == mode
                ]
                report["shadow"][f"{label}-{mode}-{kind}"] = shadow_summary(cases)
    report["skipped"] = dict(
        count=len(skipped),
        recovered={m: sum(r[m]["recovered"] for r in skipped) for m in MODES},
        reason=dict(Counter(r["skip"] for r in skipped)),
    )
    with (OUT / "scores.csv").open("w") as f:
        writer = csv.writer(f)
        fields = ["group", "index", "uid", "tile", "kind", "separate", "skip"]
        keys = list(rows[0]["before"])
        writer.writerow(fields + [m + "_" + k for m in MODES for k in keys])
        for r in rows:
            writer.writerow([r.get(k, "") for k in fields] + [r[m][k] for m in MODES for k in keys])
    write(OUT / "report.json", report)
    print(len(rows), report["skipped"])


if __name__ == "__main__":
    score()
