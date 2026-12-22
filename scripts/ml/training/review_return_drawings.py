"""Assemble a local viewer from the actual prediction rings. Never move a survey answer."""

import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
from shapely import Polygon, from_wkt

from .collect_return_profiles import PAST, TESTS
from .judge_return_drawings import (
    DEST,
    GROUPS,
    WORK,
    check,
    digest,
    measure,
    read,
    records,
    targets,
    write,
)
from .student_roof_data import CHIPS, prev

NAMES = ("standard", "trial", "confirm", "fresh", "new", "check")


def evaluate(g, records_by_id):
    check(g)
    data, old = records(g)
    changed = read(WORK / (g + "-endpoints.json"))
    first = read(prev.bank.WORK / (g + "-images.json"))["photos"] if g in TESTS else {}
    towns = (
        {r["tile"]: r["site"] for r in read(DEST / g / "sources.json")["tiles"]}
        if g in GROUPS
        else {}
    )
    for i, (r, a, (t, others)) in enumerate(zip(data, old, targets(g), strict=True)):
        row = records_by_id[i]
        if row["uid"] != t["uid"] or t["uid"] != r["uid"]:
            raise ValueError("Wrong roof")
        detail = changed.get(str(i), {})
        policy = detail.get("fitted", a)
        p = from_wkt(r["p"])
        ref = from_wkt(t["reference"])
        if row["fitted"] != measure(p, ref, policy["pick"], r["g"], others):
            raise ValueError("Different drawing")
        separate = policy.get("separate")
        if separate:
            patch = Polygon(separate["part"])
            needed = ref.difference(p)
            inside = patch.intersection(needed).area
            row["unlinked"] = (
                "match"
                if inside >= 0.65 * max(needed.area, patch.area)
                else "outside"
                if inside < 0.65 * patch.area
                else "partial"
            )
        keep = (
            row["focus"]
            or separate
            or row["before"] != row["fitted"]
            or row["id"].split("-")[0]
            in ("8FCA62C2", "F74D4422", "281E6199", "4ADD3C78", "804D3F8B")
            or (g in GROUPS and (row["fitted"]["false"] or row["expanded"] != row["fitted"]))
        )
        if not keep:
            continue
        uid = r["uid"]
        path = (
            first[uid]["path"]
            if first
            else (prev.WORK / "chips" if g == "fresh" else CHIPS) / (uid + ".png")
        )
        with Image.open(path) as im:
            size = im.size

        def ring(b, p=p):
            return b["pick"]["outline"] if b["pick"] else list(p.exterior.coords)

        nearby = [
            list(o.exterior.coords)
            for item in others
            for o in getattr(item, "geoms", [item])
            if o.geom_type == "Polygon" and p.distance(o) * r["g"] < 10
        ]
        yield dict(
            id=row["id"],
            group=g,
            site=towns.get(r["tile"], first.get(uid, {}).get("tile", r["tile"])),
            focus=row["focus"],
            surfaceScore=row.get("unlinked"),
            status=row["why"]
            if row["before"] != row["fitted"] or not a.get("pick")
            else "unchanged",
            old=ring(a),
            new=ring(policy),
            part=(policy.get("pick") or {}).get("part"),
            hold=(separate or {}).get("part"),
            candidate=r["ring"],
            ref=list(ref.exterior.coords),
            near=nearby,
            path=os.path.relpath(path, DEST),
            size=size,
            before=row["before"],
            after=row["fitted"],
            kind=row["kind"],
            shift=policy.get("shift"),
            excess=bool(row["fitted"]["false"] and not row["before"]["false"]),
        )


def local_cases():
    for r in read(DEST / "local.json")["cases"]:
        if r["code"] not in ("227", "238"):
            continue

        def shift(z, offset=r["offset"]):
            return (np.array(z) + offset).tolist()

        yield dict(
            id=r["code"],
            group="local",
            kind="edited",
            site="Mooroolbark",
            status="unchanged",
            old=shift(r["rings"]["prior"]),
            new=shift(r["rings"]["new"]),
            ref=shift(r["ref"]),
            near=[],
            path=r["src"],
            size=r["size"],
            before=r["metrics"]["prior"],
            after=r["metrics"]["new"],
        )


def assemble():
    data = defaultdict(dict)
    for name in NAMES:
        for r in read(WORK / (name + "-scores.json")):
            data[r["group"]][r["index"]] = r
    cases = [row for g in (*PAST, *GROUPS) for row in evaluate(g, data[g])]
    cases.extend(local_cases())
    cases.sort(
        key=lambda c: (
            c["id"] != "D623942E",
            not c.get("focus"),
            c["status"] != "complete",
            c["group"] != "confirm",
            c["id"],
        )
    )
    if len(cases) != len(set(c["id"] for c in cases)):
        raise ValueError("Case links must be unique")
    (DEST / "review.js").write_text(
        "const roofs = " + json.dumps(cases, allow_nan=False, separators=(",", ":")) + ";\n"
    )
    header = ["group", "id", "kind", "focus", "why", "unlinked"]
    fields = ["iou", "miss", "false", "missingM2", "excessM2", "neighbour"]
    with (DEST / "scores.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(header + [m + "_" + key for m in ("before", "fitted") for key in fields])
        for records_group in data.values():
            for r in records_group.values():
                scores = []
                for m in ("before", "fitted"):
                    s = dict(r[m], miss=int(not r[m]["recovered"]) if r["kind"] == "level" else "")
                    scores.extend(s[k] for k in fields)
                writer.writerow([r.get(k, "") for k in header] + scores)
    audit = {}
    for name, groups in {
        "drafts": TESTS,
        "confirmation": ("confirm",),
        "fourTowns": GROUPS,
        "all": data,
    }.items():
        rows = [r for g in groups for r in data[g].values() if name != "drafts" or r["focus"]]
        audit[name] = dict(
            rows=len(rows),
            withMappedNeighbour=sum(r["withNeighbours"] for r in rows),
            changed=sum(r["before"] != r["fitted"] for r in rows),
            newHits=sum(r["fitted"]["recovered"] and not r["before"]["recovered"] for r in rows),
            lostHits=sum(r["before"]["recovered"] and not r["fitted"]["recovered"] for r in rows),
            crossing=sum(r["fitted"]["neighbour"] for r in rows),
            extra=[r["id"] for r in rows if r["fitted"]["false"] and not r["before"]["false"]],
            separate=Counter(r["unlinked"] for r in rows if r.get("unlinked")),
        )
    write(
        DEST / "audit.json",
        dict(
            results=audit,
            csv=digest(DEST / "scores.csv"),
            viewer=digest(DEST / "review.js"),
            cases=len(cases),
        ),
    )
    print(len(cases), audit)


if __name__ == "__main__":
    assemble()
