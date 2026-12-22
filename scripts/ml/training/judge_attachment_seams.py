"""Compare locked footprint choices and decompose skipped matches after inference."""

import csv
from collections import Counter
from contextlib import nullcontext

from shapely import Polygon, from_wkt

from . import outer_wall_roofs as outer
from .freeze_attachment_seams import (
    CACHE,
    GROUPS,
    OUT,
    SETS,
    base,
    digest,
    jobs,
    prior,
    read,
    registered,
    signature,
    write,
)
from .judge_return_drawings import last, measure, summarise, targets

MODES = ("before", "baseline", "proposed", "wide", "straight")


def check():
    lock = read(OUT / "locked.json")
    if lock["source"] != signature() or lock["local"] != digest(OUT / "predictions.json"):
        raise ValueError("Stale inference")
    for g in SETS:
        if digest(OUT / (g + "-drawings.json")) != lock["drawings"][g]:
            raise ValueError("Predictions changed")


def judge(g):
    original = base(g)
    saved = read(prior.CACHE / (g + "-results.json")) if g in prior.SETS else None
    results = read(OUT / (g + "-drawings.json"))
    records = []
    tasks = jobs(g)
    with outer.active() if g == outer.NAME else nullcontext(), registered(g):
        refs = iter(targets(g))
        for job, (t, items, _, _) in zip(tasks, prior.inputs(prior.DEST / g), strict=True):
            assert t == job[1]
            data = prior.src.collected(job)
            for a, b in zip(items, data, strict=True):
                i = len(records)
                truth, near = next(refs)
                uid, kind = truth["uid"], truth["kind"]
                chosen = results.get(str(i), {})
                if uid != a["uid"] or uid != b["uid"] or chosen.get("uid", uid) != uid:
                    raise ValueError("Different building")
                p, ref = from_wkt(a["p"]), from_wkt(truth["reference"])
                previous = original[i]
                row = dict(
                    group=g,
                    tile=t,
                    index=i,
                    uid=uid,
                    id=uid[3:11] + ("-C" if kind == "intact" else ""),
                    kind=kind,
                    candidate=bool(b["bank"]),
                    withNeighbours=bool(near),
                    deferred=previous["action"],
                    reason=chosen.get("reason", "no option"),
                )
                for mode in MODES:
                    opt = chosen.get(mode)
                    if mode == "straight" and not opt:
                        opt = chosen.get("proposed")
                    if opt and (
                        previous.get("pick")
                        or not opt.get("review")
                        or any(Polygon(opt["part"]).distance(x) * 0.125 <= 1.25 for x in near)
                    ):
                        raise ValueError("Unsafe review")
                    row[mode] = measure(p, ref, previous.get("pick") or opt, 0.125, near)
                    if row[mode]["neighbour"]:
                        raise ValueError("Mapped overlap")
                if saved and (
                    row["baseline"] != saved[i]["proposed"] or row["before"] != saved[i]["before"]
                ):
                    raise ValueError("Prior replay mismatch")
                if kind == "level" and not row["proposed"]["recovered"]:
                    target = ref.difference(p)
                    good = set()
                    for ix, c in enumerate(b["bank"]):
                        q = Polygon(c["ring"])
                        if q.intersection(target).area >= 0.65 * max(target.area, q.area):
                            good.add(ix)
                    rank = next(
                        (n + 1 for n, j in enumerate(chosen.get("rank", [])) if j in good), None
                    )
                    row["miss"] = (
                        "first"
                        if rank == 1
                        else "other"
                        if rank
                        else "screened"
                        if good
                        else "no candidate"
                    )
                records.append(row)
        if next(refs, None) or len(records) != len(original):
            raise ValueError("Missing examples")
    write(CACHE / (g + "-scores.json"), records)
    return records


def stats(rows):
    data = {k: summarise(rows, k, MODES, False) for k in ("level", "intact")}
    data["misses"] = dict(Counter(r["miss"] for r in rows if r.get("miss")))
    data["gained"] = sum(
        r["proposed"]["recovered"] and not r["baseline"]["recovered"] for r in rows
    )
    data["lost"] = sum(not r["proposed"]["recovered"] and r["baseline"]["recovered"] for r in rows)
    return data


def score():
    check()
    last.base.score(OUT, prior.OUT)
    local = read(OUT / "local.json")
    if len(local["scores"]) != 190 or any(
        r["metrics"]["prior"] != r["metrics"]["new"] for r in local["scores"]
    ):
        raise ValueError("Changed local outlines")
    report = dict(local=local["stats"], sealed=digest(OUT / "locked.json"))
    rows = []
    for g in SETS:
        group = judge(g)
        rows.extend(group)
        report[g] = stats(group)
        print(g, len(group), flush=True)
    for name, subset in [
        ("fresh", GROUPS),
        ("last", prior.GROUPS),
        ("archive", prior.SETS),
        ("historic", prior.src.KNOWN),
    ]:
        rec = [r for r in rows if r["group"] in subset]
        report[name] = d = stats(rec)
        for k in MODES:
            p = d["level"][k]
            print(
                name,
                k,
                p["misses"],
                p["false"],
                d["intact"][k]["false"],
                round(p["iou"] * 100, 3),
                round(p["matchedM2"], 2),
                round(d["intact"][k]["excessM2"], 2),
            )
    with (OUT / "scores.csv").open("w") as f:
        writer = csv.writer(f)
        fields = ["group", "index", "uid", "tile", "kind", "reason", "miss"]
        keys = list(rows[0]["baseline"])
        writer.writerow(fields + [m + "_" + k for m in MODES for k in keys])
        writer.writerows(
            [[r.get(k, "") for k in fields] + [r[m][k] for m in MODES for k in keys] for r in rows]
        )
    write(OUT / "report.json", report)
    print(len(rows), report["fresh"]["misses"])


if __name__ == "__main__":
    score()
