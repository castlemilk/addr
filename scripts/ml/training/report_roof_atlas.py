"""Build one read-only dashboard. Keep the signed parent inspector and its report intact."""

import csv
import json
import os
from pathlib import Path

from PIL import Image
from shapely.geometry import Polygon, shape

from . import train_roof_atlas as train
from .capture_roof_atlas import OUT, digest, read
from .judge_eave_observer import POLY
from .judge_roof_atlas import LOCK, PACKET

BASE = Path(__file__).with_name("report_eave_observer.html")
UI = Path(__file__).with_suffix(".html")


def training_set():
    """Reconstruct inclusion flags from the exact edge IDs used by the frozen fit."""
    side = train.prior.side
    entries = []

    def add(key, group, roof, label, src, used):
        if (
            src["role"] != "train"
            or label["role"] != "train"
            or digest(src["photo"]) != label["sha"]
        ):
            raise ValueError("Invalid development source")
        with Image.open(src["photo"]) as im:
            size = im.size
        xy = side.edges.spans(roof)[0].tolist()
        if not used or not set(used) <= set(range(len(xy))):
            raise ValueError("Missing training eave " + key)
        entries.append(
            dict(
                key=key,
                group=group,
                xy=xy,
                size=size,
                photo=os.path.relpath(src["photo"], OUT),
                used=used,
                confidence=label["confidence"],
                note=label["note"],
            )
        )

    for key, label, src in side.fit.training("train"):
        roof = shape(label["full"])
        used = [i for i, length in enumerate(side.edges.spans(roof)[3]) if length * src["g"] >= 1.0]
        add(key, "original", roof, label, src, used)
    for tag, marks, fit, field in [
        ("earlier", train.prior.MARKS, train.prior.FIT, "added"),
        ("new", train.MARKS, train.FIT, "newEdges"),
    ]:
        ids = set(read(fit)[field])
        for label in read(marks)["rows"]:
            key = label["id"]
            used = []
            for i in range(len(label["points"])):
                edge = f"{key}/{i}"
                if edge in ids:
                    ids.remove(edge)
                    used.append(i)
            add(key, tag, Polygon(label["points"]), label, label, used)
        if ids:
            raise ValueError("Training ID mismatch")
    stats = read(train.FIT)
    if (
        len({e["key"] for e in entries}) != len(entries)
        or len(entries) != stats["trainRoofs"]
        or sum(len(e["used"]) for e in entries) != stats["edges"]
    ):
        raise ValueError("Training count mismatch")
    return entries


def audit_labels(rows):
    """A disagreement is a reason for review. Neither outline is aligned to the other."""
    audit = {}
    for r in rows:
        if r["kind"] != "local":
            continue
        m = r["review"]
        t = m["targets"]
        base = "edited" if "edited" in t else "accepted"
        key = base + "_review"
        x = POLY(t[base]["truth"])
        y = POLY(t[key]["truth"]) if key in t else None
        row = dict(
            saved=base, redraw=key, number=m["number"], confidence=m["confidence"], note=m["note"]
        )
        if y is not None:
            row.update(
                iou=x.intersection(y).area / x.union(y).area,
                onlySaved=x.difference(y).area * r["g"] ** 2,
                onlyRedraw=y.difference(x).area * r["g"] ** 2,
            )
        audit[str(m["number"])] = row
    return audit


def export_items(data, audit):
    """One row per evaluation item using the grid's default reference. Blank means unscored."""
    rows = []
    for r in data["rows"]:
        m = r["review"]
        if r["kind"] == "local":
            key = audit[str(m["number"])]["saved"]
        elif r["kind"] == "transfer":
            key = "fresh" if r["fresh"] else "blind"
        else:
            key = r["kind"]
        t = m["targets"].get(key)
        row = dict(
            item=m["number"],
            cohort=key,
            item_id=r["code"],
            scored=bool(t),
            label_iou=audit.get(str(m["number"]), {}).get("iou"),
            block=t["cause"] if t else None,
        )
        for tag in ("before", "old_sam", "sam", "sam_auto"):
            scores = t["values"][tag] if t else {}
            for metric in (
                "iou",
                "coverage",
                "maxM",
                "missing",
                "extra",
                "falseAdd",
                "falseCut",
                "changed",
            ):
                row[tag + "_" + metric] = scores.get(metric)
        rows.append(row)
    if len({(r["item"], r["cohort"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate item")
    with (OUT / "items.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def render(data):
    html = BASE.read_text()
    css, js = UI.read_text().strip().split("<script>")
    edits = {
        '<a href="comparison.json">Scores</a>': '<a href="items.csv" download>Item scores (CSV)</a> · <a href="comparison.json">Group scores</a>',
        "</style></head>": "</style>" + css + "</head>",
        "Roof diagnostics • addr": "Roof quality and coverage · addr",
        "const groups={": "const groups={fresh:'Canberra · new blind',",
        "const names={": "const names={straight:'Straight eaves',refit:'Straight + refit',",
        "Object.entries({inspect:": "Object.entries({heat:'Heatmap',inspect:",
        "if(tab==='results')": "if(tab==='heat'){heatmap();return}if(tab==='results')",
        "jump(location.hash.slice(1)||'111')": js.removesuffix("</script>").strip(),
        "blind:'Canberra · all 16'": "blind:'Canberra · all 50',fresh:'Canberra · new 34'",
        "All cases · 230": "All cases · " + str(len(data["rows"])),
        "filter==='blind'&&r.kind==='transfer'": "filter==='blind'&&r.kind==='transfer'||filter==='fresh'&&r.fresh",
        "ref==='blind'?'Blind read'": "(ref==='blind'||ref==='fresh')?'Blind read'",
        "44 new outlines added 203 eaves to 329 earlier examples.": "76 new training outlines added 337 eaves to 532 earlier examples.",
        "Seven difficult eaves": "Recurring eave errors",
        "Peak mass measures concentration within three bins, not the chance of being correct.": "Peak mass measures concentration within three bins.",
        "a[k].falseCut,pct(a[k].iou)": "a[k].falseCut,pct(a[k].iou),pct(a[k].coverage)",
        "'False cuts','Overlap']": "'False cuts','Overlap','Edge coverage']",
        "'paired','shift','sam_auto'].map(row)": "'paired','shift','straight','refit','sam_auto'].map(row)",
        "Canberra started with 24 separate image windows. The detector supplied 16 eligible crops. An independent AI reader could trace 11 unambiguous four-sided roofs. Five remain unscored.": "Across 72 Canberra windows, 50 candidates passed selection. Independent AI readers traced 11 of the previous 16 roofs and 17 of the new 34. The other 22 selected roofs remain unscored.",
        "['R8a39c','Recovered in the raw fit'],['Ra9c25','False cut'],['Rbb14e','Large remaining gap']": "['R83494','Avoided an unnecessary move'],['Rb1563','Pale roof join'],['R73db2','Extra end strip']",
        "• ${names[k]}": "• ${k==='archive'?'Saved outline':names[k]}",
        "function extent(r,detail=true){": "function extent(r,detail=true,reference=ref){",
        "...(target(r)?.truth": "...(r.review.targets[reference]?.truth",
        "function picture(r,k,color,detail,marks,small=false){": "function picture(r,k,color,detail,marks,small=false,reference=ref){const target=record=>record.review.targets[reference]",
        "const view=extent(r,detail),unit": "const view=extent(r,detail,reference),unit",
        "picture(r,'sam',colors.new,true,true,true)": "picture(r,'sam',colors.new,true,true,true,preferred(r))",
        "if(b.dataset.tab){tab=b.dataset.tab;render();return}": "if(b.dataset.tab){if(b.dataset.tab==='inspect'&&tab==='heat'){jump(H.select,sourceKey(itemByCode.get(H.select)));return}tab=b.dataset.tab;render();return}",
        "ref=reference&&current().review.targets[reference]?reference:preferred(current())": "ref=reference||preferred(current())",
        "const refOptions=Object.fromEntries(Object.keys(m.targets).map(k=>[k,groups[k]]))": "const refOptions={...(!t?{[ref]:'No reference'}:{}),...Object.fromEntries(Object.keys(m.targets).map(k=>[k,groups[k]]))}",
        "t?select('Reference',refOptions,ref)": "Object.keys(m.targets).length?select('Reference',refOptions,ref)",
    }
    for old, new in edits.items():
        if html.count(old) != 1:
            raise ValueError("Inspector contract changed at " + old)
        html = html.replace(old, new)
    return html.replace(
        "__PACKET__",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c"),
    )


def main():
    if any(digest(f) != h for f, h in read(LOCK)["files"].items()):
        raise ValueError("Assessment data changed")
    data = read(PACKET)
    audit = audit_labels(data["rows"])
    train.seal(OUT / "labels.json", audit)
    export_items(data, audit)
    page = render(dict(data, trainingSet=training_set(), labels=audit))
    (OUT / "index.html").write_text(page)
    print("Dashboard", len(page))


if __name__ == "__main__":
    main()
