"""Build one offline, toggleable view of source pixels in the same coordinate frame."""

import csv
import io
import json
import os
from pathlib import Path

from PIL import Image
from shapely import Polygon

from . import grade_canopy_spans as grade
from .reserve_canopy_spans import INPUT, OUT, WORK, confirm, read

VIEW = OUT / "index.html"
SHEET = OUT / "local.csv"
HTML = Path(__file__).with_name("review_canopy_spans.html")
DRAFT = OUT / "readings.json"
CONTEXT = OUT / "context.json"


def local_csv(data):
    f = io.StringIO(newline="")
    fields = [
        "iou",
        "maxM",
        "falseAdd",
        "falseCut",
        "contact",
        "missing",
        "extra",
        "addedM2",
        "outsideM2",
    ]
    methods = ["before", "previous", "combined", "filtered", "routed", "final"]
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "case",
            "label",
            "set",
            "multiple",
            "proposals",
            "canopy",
            "exterior",
            "passesInBank",
            "passingExterior",
            "reason",
            "rankScore",
            "beyondToleranceM2",
            "changedFromPrevious",
        ]
        + [m + "_" + k for m in methods for k in fields]
    )
    for k, r in data.items():
        if r["mode"] != "local":
            continue
        o = r["options"]
        w.writerow(
            [
                k,
                r["name"],
                r["group"],
                r["priority"],
                o["total"],
                r["available"],
                r["eligible"],
                o["passes"],
                r["passingEligible"],
                r["reason"],
                r["decisionScore"],
                o["beyondM2"],
                r["increment"]["final"]["changed"],
            ]
            + [r["values"][m][j] for m in methods for j in fields]
        )
    return f.getvalue()


def details():
    data = read(grade.ITEMS)
    packet = read(INPUT)
    draft = read(DRAFT)["items"]
    raw = read(CONTEXT)
    confirm({rec["frame"][0]: rec["sha"] for rec in raw.values()})
    bank = {r["key"]: r["options"] for r in read(WORK / "local.json")}
    outer = read(grade.final.FINAL)["local"]
    images = {}
    items = {}
    for k, r in data.items():
        code = r["key"]
        meta = packet["photos"][code]
        path = meta["photo"]
        if path not in images:
            with Image.open(path) as im:
                images[path] = im.size
        shift = packet["rows"][code]["alignment"]["shiftM"] if r["mode"] == "local" else [0, 0]
        drawings = {
            s: r["drawings"][s] for s in ("before", "previous", "combined", "routed", "final")
        }
        drawings["truth"] = r["truth"]
        if k + "/local" in outer:
            ranks = outer[k + "/local"]["ranks"]
            if ranks:
                drawings["withheld"] = bank[k][ranks[0]["index"]]["shape"]
        c = raw.get(k, {}).get("frame")
        if c:
            c = [os.path.relpath(c[0], OUT), *c[1:]]
        if k in draft:
            q = Polygon(draft[k]["outline"])
            if not q.is_valid or q.is_empty:
                raise ValueError(k)
        items[k] = dict(
            key=code,
            name=r["name"],
            group=r["group"],
            priority=r["priority"],
            source=os.path.relpath(path, OUT),
            dims=images[path],
            g=meta["g"],
            shift=shift,
            older=c,
            draft=draft.get(k),
            probe=r.get("shiftProbe"),
            all=r["options"]["total"],
            eligible=r["eligible"],
            reason=r["reason"],
            obstructed=r["available"],
            drawings=drawings,
            metrics={
                m: {
                    j: z[j]
                    for j in ("iou", "missing", "extra", "maxM", "falseAdd", "changed", "outsideM2")
                }
                for m, z in r["values"].items()
                if m in drawings
            },
            attempts=[m for m in ("combined", "routed") if r["increment"][m]["falseAdd"]],
        )
    groups = dict(
        focus=list(grade.first.FOCUS),
        multiple=[k for k, v in items.items() if v["priority"]],
        rejected=[
            k for k, v in items.items() if v["attempts"] and v["group"] in ("edited", "accepted")
        ],
        edited=[k for k, v in items.items() if v["group"] == "edited"],
        accepted=[k for k, v in items.items() if v["group"] == "accepted"],
        extra=[k for k, v in items.items() if v["group"] == "archive-raw"],
        checks=[
            k
            for k in items
            if k in ("H24b/intact", "254/intact-setback", "262/intact-setback") or "obscured" in k
        ],
    )
    return dict(groups=groups, items=items)


def render(info):
    return HTML.read_text().replace(
        "__CASES__", json.dumps(info, separators=(",", ":")).replace("</", "<\\/")
    )


def main():
    info = details()
    VIEW.write_text(render(info))
    SHEET.write_text(local_csv(read(grade.ITEMS)))
    print(len(info["items"]), "records", VIEW)


if __name__ == "__main__":
    main()
