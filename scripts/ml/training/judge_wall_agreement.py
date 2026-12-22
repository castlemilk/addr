"""Distinguish suggested shapes from predictions. Score the reserved extra tiles only after freezing."""

import csv
from pathlib import Path

from shapely import Polygon, from_wkt

from . import freeze_wall_agreement as runner
from .freeze_wall_agreement import DEST, EVAL, OUT, G, baseline, digest, inputs, more, read, write
from .judge_wall_sections import CACHE, measure, summarise, targets


def fresh():
    g = more.NAME
    changes = read(OUT / (g + "-changes.json"))
    old = baseline(g)
    with more.active(), more.experiment.register():
        raw = (r for _, items, _, _ in inputs(DEST / g) for r in items)
        for i, (a, r, (truth, near)) in enumerate(zip(old, raw, targets(g), strict=True)):
            uid = truth["uid"]
            if r["uid"] != uid:
                raise ValueError("Reordered fresh data")
            b = changes.get(str(i), a)
            p = from_wkt(r["p"])
            ref = from_wkt(truth["reference"])
            kind = truth["kind"]
            before, after = [measure(p, ref, v["pick"], G, near) for v in (a, b)]
            row = dict(
                id=uid[3:11] + ("-C" if kind == "intact" else ""),
                uid=uid,
                group=g,
                index=i,
                kind=kind,
                candidate=bool(r["q"]),
                withNeighbours=bool(near),
                deferred=a["action"],
                before=before,
                after=after,
                changed=a is not b,
            )
            if a is not b:
                part = Polygon(b["pick"]["part"])
                row.update(clearance=b["pick"]["clearance"], source=b["pick"]["source"])
                if a["pick"] or any(part.distance(o) * G <= 1.25 for o in near):
                    raise ValueError("Unsafe change")
            yield row


def check():
    lock = read(OUT / "review-lock.json")
    if (
        lock["rule"] != digest(OUT / "agreement.json")
        or lock["fresh"] != digest(more.OUT / "baseline.json")
        or lock["runner"] != digest(Path(runner.__file__))
    ):
        raise ValueError("Model or split changed")
    for g in (*EVAL, more.NAME):
        for key in ("changes", "review"):
            if digest(OUT / (g + "-" + key + ".json")) != lock["waves"][g][key]:
                raise ValueError("Missing prediction lock")


def main():
    check()
    all_rows = []
    for g in (*EVAL, more.NAME):
        reviews = read(OUT / (g + "-review.json"))
        changes = read(OUT / (g + "-changes.json"))
        if g == more.NAME:
            rows = list(fresh())
            tiles = [t for t, _, n, _ in read(more.OUT / "reserve.json")["tiles"] for _ in range(n)]
            for row, t in zip(rows, tiles, strict=True):
                row["tile"] = t
            write(CACHE / (g + "-scores.json"), rows)
        else:
            rows = read(CACHE / (g + "-scores.json"))
        for r in rows:
            k = str(r["index"])
            r["review"] = r["after"] if k in reviews else r["before"]
            if k in reviews:
                if reviews[k]["outline"] != changes[k]["pick"]["outline"]:
                    raise ValueError("Different footprint")
                print(g, k, r["id"], r["source"], r["review"]["recovered"], r["review"]["false"])
            if r["changed"] and g == more.NAME:
                print("Extra result", k, r["id"], r["before"]["iou"], r["after"]["iou"])
            if r["after"]["neighbour"]:
                raise ValueError("Mapped neighbour entered")
        all_rows += rows
    summary = {}
    groups = dict(
        original=["oblique"], legacy=["trial", "confirm"], first=["wall"], fresh=[more.NAME]
    )
    for name, waves in groups.items():
        rows = [r for r in all_rows if r["group"] in waves]
        summary[name] = {
            k: summarise(rows, k, ("before", "after", "review"), False) for k in ("level", "intact")
        }
    with (OUT / "comparison.csv").open("w") as f:
        writer = csv.writer(f)
        methods = ["before", "after", "review"]
        writer.writerow(
            [
                "set",
                "index",
                "id",
                "tile",
                "kind",
                "changed",
                "method",
                "clearance",
                "reason",
                "suggested",
            ]
            + [a + "_" + m for a in methods for m in all_rows[0]["before"]]
        )
        for r in all_rows:
            writer.writerow(
                [
                    r["group"],
                    r["index"],
                    r["uid"],
                    r["tile"],
                    r["kind"],
                    r["changed"],
                    r.get("source"),
                    r.get("clearance"),
                    r.get("audit", {}).get("reason"),
                    r["before"] != r["review"],
                ]
                + [v for a in methods for v in r[a].values()]
            )
    write(OUT / "comparison.json", dict(lock=digest(OUT / "review-lock.json"), results=summary))


if __name__ == "__main__":
    main()
