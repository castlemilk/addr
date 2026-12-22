"""Diagnostic only. Estimate the ceiling of selecting pairs after the survey is revealed."""

import csv
from itertools import combinations

from shapely import Polygon, from_wkt, get_parts

from .freeze_cover_spans import GROUPS, LOCK, OUT, collect, data, jobs, model, read, verify
from .reserve_cover_spans import ROOT, digest, write


def describe(a, t, bank, r):
    p = from_wkt(a["p"])
    miss = from_wkt(t["reference"]).difference(p)
    areas = sorted((q.area * data.G**2 for q in get_parts(miss)), reverse=True)
    proposals = bank["options"]
    usable = []
    hits = 0
    for q in proposals:
        shape = Polygon(q["outline"])
        added = shape.difference(p)
        hit = added.intersection(miss).area
        if hit >= 0.65 * max(miss.area, added.area):
            hits += 1
        if hit * data.G**2 > 0.5:
            usable.append((shape, model.eligible(q)))
    if hits != int(r["matches"]):
        raise ValueError("Mismatch against frozen score")
    possible = clear = False
    if not hits:
        for (u, first), (v, second) in combinations(usable, 2):
            both = u.union(v)
            if both.geom_type != "Polygon" or both.interiors:
                continue
            part = both.difference(p)
            if part.intersection(miss).area >= 0.65 * max(miss.area, part.area):
                possible = True
                clear |= bool(first and second)
    return dict(
        uid=a["uid"],
        group=r["group"],
        focus=r["previousClass"],
        parts=[round(q, 3) for q in areas if q >= 0.5],
        single=bool(hits),
        pair=possible,
        eligiblePair=clear,
        twoLarge=sum(q >= 4 for q in areas) > 1,
        largestBelow65=areas[0] < 0.65 * sum(areas),
    )


def audit():
    verify()
    report = read(OUT / "results.json")
    if report["stamp"] != digest(LOCK):
        raise ValueError("Wrong experiment")
    with (OUT / "scores.csv").open() as f:
        table = {(r["group"], int(r["index"])): r for r in csv.DictReader(f)}
    rows = []
    for group in GROUPS:
        index = 0
        for j in jobs(group):
            path = ROOT / (j[1] + "-labels.json")
            if digest(path) != j[2][2]:
                raise ValueError("Wrong reference")
            for a, t, b in zip(data.inputs(j)[0], read(path), collect.load(j), strict=True):
                r = table[group, index]
                index += 1
                if not r["uid"] == a["uid"] == t["uid"] == b["uid"]:
                    raise ValueError("Wrong pairing")
                if t["kind"] == "level" and r["combined_recovered"] == "False":
                    rows.append(describe(a, t, b, r))
        for label in ["all", "unmatched", "original"]:
            selected = [
                r
                for r in rows
                if r["group"] == group
                and (
                    label == "all"
                    or (label == "unmatched" and not r["single"])
                    or (label == "original" and r["focus"] in ("wrong", "missing"))
                )
            ]
            print(
                group,
                label,
                len(selected),
                {
                    k: sum(r[k] for r in selected)
                    for k in ("twoLarge", "largestBelow65", "pair", "eligiblePair")
                },
            )
    dest = OUT / "shape-ceiling.json"
    record = dict(stamp=report["stamp"], cases=rows)
    if dest.exists():
        if record != read(dest):
            raise ValueError("Changed diagnosis")
    else:
        write(dest, record)
    print(next(r for r in rows if "07FF9604" in r["uid"]))


if __name__ == "__main__":
    audit()
