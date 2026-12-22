"""Score the signed comparison and recheck. Build a local viewer of the unchanged photos."""

import csv
import json
import os
from collections import Counter
from pathlib import Path

from PIL import Image
from shapely import from_wkt

from .blind_student_inputs import ROOT, inputs
from .confirm_roof_student import CHECK, guard, records
from .score_roof_student import TAGS, choices, measure, summarise, targets, verify
from .student_roof_data import CHIPS, DEST, WORK, digest, prev, read, write

MODES = ("base", "control", "photo", "before", "initial", "safe", "draft")
SETS = {**TAGS, "check": ("check",)}


def verify_extra():
    verify()
    f = read(CHECK / "freeze.json")
    if (
        f["policy"] != digest(DEST / "contrast.json")
        or f["plan"] != digest(CHECK / "reserve.json")
        or f["inputs"] != digest(WORK / "check.json")
        or f["baseline"] != digest(DEST / "freeze.json")
        or read(DEST / "contrast.json")["rule"] != digest(Path(guard.__file__))
    ):
        raise ValueError("Changed confirmation")
    for group, v in f["groups"].items():
        if v["raw"] != digest(WORK / (group + "-sealed.json")) or v["guarded"] != digest(
            WORK / (group + "-guarded.json")
        ):
            raise ValueError("Changed choices")


def refs(g):
    if g != "check":
        yield from targets(g)
        return
    files = {t: s[2] for t, s, *_ in read(CHECK / "reserve.json")["tiles"]}
    for t, entries, near, _ in inputs(CHECK):
        f = ROOT / (t + "-labels.json")
        if digest(f) != files[t]:
            raise ValueError("Different survey")
        for b, r in zip(entries, read(f), strict=True):
            if b["uid"] != r["uid"]:
                raise ValueError("Wrong pairing")
            yield r, near[r["uid"]]


def review(tag, g, focus, cards):
    data, output = records(g)
    final = read(WORK / (g + "-guarded.json"))
    if tag == "standard":
        photos = read(prev.bank.WORK / (g + "-images.json"))["photos"]
    for i, (r, a, t, (s, others)) in enumerate(zip(data, output, final, refs(g), strict=True)):
        uid = r["uid"]
        if a["uid"] != uid or s["uid"] != uid or a["key"] != r["key"]:
            raise ValueError("Wrong pairing")
        p, truth = from_wkt(r["p"]), from_wkt(s["reference"])
        q = choices(a)
        q = dict(
            base=q["base"],
            control=q["control"],
            photo=q["photo"],
            before=q["before"],
            initial=q["after"],
            safe=t["pick"],
            draft=t["pick"] or t["draft"],
        )
        seen = {}
        stats = {}
        for k, v in q.items():
            z = str(v["outline"]) if v else ""
            if z not in seen:
                seen[z] = measure(p, truth, v, r["g"], others)
            stats[k] = seen[z]
        if any(b["neighbour"] for b in seen.values()):
            raise ValueError("Mapped encroachment")
        is_target = (g, r["key"]) in focus
        key = uid[3:11] + ("-C" if s["kind"] == "intact" else "")
        yield dict(
            id=key,
            uid=uid,
            tag=tag,
            group=g,
            index=i,
            kind=s["kind"],
            candidate=bool(r["count"]),
            focus=is_target,
            withNeighbours=bool(others),
            deferred=t["action"],
            clearance=r["clearance"],
            score=t.get("score"),
            **stats,
        )
        if s["kind"] == "intact" and not any(q.values()):
            continue
        path = (
            Path(photos[uid]["path"])
            if tag == "standard"
            else (prev.WORK / "chips" if tag == "fresh" else CHIPS) / (uid + ".png")
        )
        with Image.open(path) as im:
            size = im.size
        margin = r["clearance"]
        near = [
            list(b.exterior.coords)
            for other in others
            for b in getattr(other, "geoms", [other])
            if b.geom_type == "Polygon" and p.distance(b) * r["g"] < 12
        ]
        box = list(p.exterior.coords)
        cards.append(
            dict(
                id=key,
                tag=tag,
                kind=s["kind"],
                focus=is_target,
                path=os.path.relpath(path, DEST),
                size=size,
                ref=list(truth.exterior.coords),
                refholes=[list(h.coords) for h in truth.interiors],
                scores=stats,
                action=t["action"],
                added=stats["safe"]["changed"] and not stats["before"]["changed"],
                error=stats["safe"]["false"] and not stats["before"]["false"],
                first=r["ring"],
                others=near,
                margin=round(margin, 2) if r["ring"] and margin < 1000 else None,
                **{k: v["outline"] if v else box for k, v in q.items()},
            )
        )


def run():
    verify_extra()
    focus = {
        (r["group"], r["key"])
        for r in read(prev.DEST / "standard-recheck.json")["changed"]
        if r["focus"] and not r["after"]["recovered"]
    }
    tags = {}
    cards = []
    rows = []
    fields = [
        "misses",
        "false",
        "iou",
        "missingM2",
        "excessM2",
        "matchedM2",
        "neighbour",
        "changed",
    ]
    first = read(DEST / "comparison.json")
    for tag, groups in SETS.items():
        data = [v for g in groups for v in review(tag, g, focus, cards)]
        report = {k: summarise(data, k, MODES, False) for k in ("level", "intact")}
        if tag == "standard":
            sub = [r for r in data if r["focus"]]
            if len(sub) != 46:
                raise ValueError("Different target list")
            report["focus"] = summarise(sub, "level", MODES, False)
            print("focus", Counter(t["deferred"] for t in sub))
        for k, a in report.items():
            if tag != "check":
                for method, old in (("before", "before"), ("initial", "after"), ("photo", "photo")):
                    for item in fields:
                        if (
                            abs((a[method][item] or 0) - (first["summary"][tag][k][old][item] or 0))
                            > 1e-8
                        ):
                            raise ValueError("Changed outcomes")
            print(
                tag,
                k,
                a["n"],
                [
                    (a[m]["misses"], a[m]["false"], round(float(a[m]["iou"] * 100), 4))
                    for m in ("base", "photo", "before", "initial", "safe", "draft")
                ],
            )
        tags[tag] = report
        rows.extend(data)
    write(WORK / "all.json", rows)
    write(
        DEST / "results.json",
        dict(
            summary=tags,
            local=first["local"],
            policy=digest(CHECK / "freeze.json"),
            source=digest(Path(__file__)),
        ),
    )
    with (DEST / "review.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        keys = [
            "tag",
            "id",
            "uid",
            "group",
            "kind",
            "focus",
            "deferred",
            "withNeighbours",
            "clearance",
            "score",
        ]
        cols = ["recovered", "false", "iou", "missingM2", "matchedM2", "excessM2", "neighbour"]
        writer.writerow(keys + [f"{m}_{k}" for m in MODES for k in cols])
        for r in rows:
            writer.writerow([r[k] for k in keys] + [r[m][k] for m in MODES for k in cols])
    cards.sort(key=lambda r: (not r["focus"], not r["added"], r["action"] != "check", r["id"]))
    original = json.loads(
        (prev.DEST / "review.js").read_text().split(" = ", 1)[1].strip().rstrip(";")
    )
    for r in original:
        if r["tag"] == "local":
            cards.append(dict(r, path="../" + r["path"]))
    if len(set(v["id"] for v in cards)) != len(cards):
        raise ValueError("ID collision")
    (DEST / "review.js").write_text(
        "const cases = " + json.dumps(cards, separators=(",", ":")) + ";\n"
    )
    print("viewer", len(cards))


if __name__ == "__main__":
    run()
