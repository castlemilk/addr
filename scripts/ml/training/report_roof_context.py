"""Write a local viewer. Aerials are local file references and never uploaded."""

import csv
import json
from pathlib import Path

from shapely import Polygon

from . import assess_roof_context as assess
from .hold_roof_context import EXT
from .reserve_roof_context import FIXED, OUT, digest, read, seal
from .windows_roof_context import WINDOWS


def prepare():
    w = {z["id"]: z for z in read(WINDOWS) + read(EXT)}
    records = read(assess.ITEMS)
    if digest(assess.ITEMS) != read(assess.STATS)["items"]:
        raise ValueError("score mismatch")
    notes = read(OUT / "notes.json")
    cat = {str(z["id"]): z for z in read(FIXED)}
    reg = read(OUT.parent / "eave-fascia/registration.json")
    data = []
    for r in records:
        k = r["id"]
        frame = w[k]
        source = None
        if k in cat:
            a = cat[k]
            b = reg[a["code"]]
            if b["sha"] != frame["sha"] or b["source"] != a["base"]:
                raise ValueError(k)
            photo = Path("data/scenes") / a["scene"] / (a["base"] + ".png")
            if not photo.is_file():
                raise ValueError(photo)
            source = dict(path="../../../" + str(photo), matrix=b["transform"], size=b["size"])
        vals = r["values"]
        figures = {s: r["drawings"][s] for s in ["before", "after", "extent", "primary", "main"]}
        chk = r["surface"] or {}
        extra = chk.get("pieces", [])
        area = sum(Polygon(*v).area for v in extra) * frame["g"] ** 2
        points = [u for f in [r["truth"], *figures.values(), r["alt"]] if f for u in f[0]]
        x, y = zip(*points, strict=True)
        side = min(max(max(x) - min(x), max(y) - min(y)) + 6.5 / frame["g"], max(frame["size"]))
        rect = [
            min(max(0, (max(v) + min(v) - side) * 0.5), max(0, d - side))
            for v, d in zip((x, y), frame["size"], strict=True)
        ] + [side, side]
        areaFlags = [
            "missing start" if not figures["before"] else "",
            "near another roof" if chk.get("nearby") else "",
            "separate section" if extra else "",
            "ambiguous extent" if r["layerReason"] == "ambiguous extent" else "",
        ]
        data.append(
            dict(
                id=k,
                group=r["group"],
                title=r["title"],
                path="../../../" + frame["photo"],
                size=frame["size"],
                crop=rect,
                source=source,
                flags=[i for i in areaFlags if i],
                area=round(area, 2),
                draw=figures,
                truth=r["truth"],
                alt=r["alt"],
                covers=r.get("covers", []),
                pending=extra,
                values={s: vals[s] for s in figures},
                altValues={s: r["photoValues"][s] for s in figures}
                if r.get("photoValues")
                else None,
                note=notes.get(k, r.get("note", "")),
                confidence=r.get("confidence", ""),
            )
        )
    order = list(notes)
    return sorted(
        data,
        key=lambda v: (
            order.index(v["id"])
            if v["id"] in notes
            else len(notes) - v["area"] / 500
            if v["area"]
            else len(notes) + 1
        ),
    )


def main():
    blocks = prepare()
    with (OUT / "items.csv").open("w", newline="") as f:
        w = csv.writer(f)
        fields = [
            "iou",
            "maxM",
            "missing",
            "extra",
            "addedM2",
            "outsideM2",
            "changed",
            "falseAdd",
            "falseCut",
            "contact",
        ]
        w.writerow(["id", "group", "title", "layer", *fields, "queue_area_m2", "flags", "note"])
        for r in blocks:
            for k, v in r["values"].items():
                w.writerow(
                    [
                        r["id"],
                        r["group"],
                        r["title"],
                        k,
                        *[v[c] for c in fields],
                        r["area"],
                        " / ".join(r["flags"]),
                        r["note"],
                    ]
                )
    windows = {v["id"]: v for v in read(WINDOWS) + read(EXT)}
    layers = [
        dict(
            id=r["id"],
            photo=r["path"],
            g=w["g"],
            sha=w["sha"],
            shape=r["pending"],
            flags=r["flags"],
            m2=r["area"],
            assessment=r["note"],
            trainingEligible=False,
        )
        for r in blocks
        if r["pending"]
        for w in [windows[r["id"]]]
    ]
    seal(
        OUT / "cover-review.json",
        dict(
            units="native pixels, exterior followed by holes. Review only. All layers are unapproved.",
            lock=digest(assess.layer.FROZEN),
            rows=layers,
        ),
    )
    diag = read(OUT / "alignment-limits.json")
    if diag["items"] != digest(assess.ITEMS):
        raise ValueError("alignment cases")
    for item in blocks:
        item["limits"] = diag["rows"].get(item["id"])
    featured = ["281", "277", "240", "307", "302", "H22d", "310", "273", "X26", "X4"]
    blocks.sort(key=lambda v: featured.index(v["id"]) if v["id"] in featured else len(featured))
    template = Path(__file__).with_name("review_roof_context.html").read_text()
    assert template.count("__CARDS__") == 1
    (OUT / "index.html").write_text(
        template.replace(
            "__CARDS__",
            json.dumps(blocks, separators=(",", ":"), allow_nan=False).replace("</", "<\\/"),
        )
    )
    print(len(blocks), len(layers))


if __name__ == "__main__":
    main()
