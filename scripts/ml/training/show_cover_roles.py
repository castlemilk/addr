"""Read-only inspection of the locked drawings. Verify overlap before presenting any outline."""

import json
import os
from pathlib import Path

from PIL import Image
from shapely import Polygon, from_wkt, union_all

from .check_cover_layers import CACHE, GROUPS, OUT, check, read
from .freeze_join_review import CHIPS
from .review_wall_sections import data

ORDER = ["BAB4029F", "AE39111B", "364CA0F4-C", "D516F2EF", "D89AE248", "12EF4A8E", "03D8D2F2-C"]


def record(r, d):
    a, y = next(
        (a, y)
        for a, y in data(r["tile"])
        if a["uid"] == r["uid"] == y["uid"] and y["kind"] == r["kind"]
    )
    p, ref = from_wkt(a["p"]), from_wkt(y["reference"])

    def shape(k):
        poly = Polygon(d[k]["outline"]) if d.get(k) else p
        if abs(poly.intersection(ref).area / poly.union(ref).area - r[k]["iou"]) > 1e-6:
            raise ValueError((k, r["id"]))
        return dict(outline=list(poly.exterior.coords), **r[k])

    file = CHIPS / (r["uid"] + ".png")
    with Image.open(file) as photo:
        size = photo.size
    extra = [q["part"] for q in d["separate"]]
    options = union_all([Polygon(q) for q in extra]).difference(p)
    return dict(
        id=r["id"],
        group=r["group"],
        kind=r["kind"],
        tile=r["tile"],
        path=os.path.relpath(file, OUT),
        size=size,
        previous=shape("previous"),
        roles=shape("roles"),
        layers=shape("layers"),
        parts=[q["part"] for q in (d["layers"] or {}).get("parts", [])],
        ref=list(ref.exterior.coords),
        extra=extra,
        uses=[q["possibleUse"] for q in d["separate"]],
        inside=options.intersection(ref).area / 64,
        outside=options.difference(ref).area / 64,
    )


def detached(head, here):
    file = OUT / "detached.json"
    if not file.exists():
        return
    records = []
    for d in read(file)["records"]:
        if not d.get("hint"):
            continue
        folder = CACHE / "garden" if d["cohort"] == "small" else CHIPS
        f = folder / (d["uid"] + ".png")
        with Image.open(f) as im:
            size = im.size
        q = d["hint"]
        records.append(
            dict(
                id=d["uid"][3:11],
                path=os.path.relpath(f, OUT),
                size=size,
                group=d["cohort"],
                part=q["part"],
                gap=d["gap"],
                question=d["status"],
                structure=d["structure"],
                tile=d["tile"],
            )
        )
    template = (here / "detached_covers.html").read_text()
    (OUT / "detached.html").write_text(
        head.replace("Main roof or separate cover?", "Detached structures")
        + template.replace("__CASES__", json.dumps(records, allow_nan=False))
    )


def build():
    check()
    cases = []
    for g in GROUPS:
        plans = read(OUT / (g + ".json"))
        for r in read(CACHE / (g + "-layers.json")):
            d = plans.get(str(r["index"]))
            if not d or (not r["separate"] and r["previous"] == r["layers"] == r["roles"]):
                continue
            cases.append(record(r, d))
    cases.sort(key=lambda s: ORDER.index(s["id"]) if s["id"] in ORDER else len(ORDER))
    for c in cases:
        if c["group"] == "shelter":
            print(c["id"], c["inside"], c["outside"])
    here = Path(__file__).parent
    head = (here / "attachment_review.html").read_text().split("</style>")[0]
    head = head.replace("Which roofs are attached?", "Main roof or separate cover?")
    template = (here / "cover_layers.html").read_text()
    (OUT / "index.html").write_text(
        head + template.replace("__CASES__", json.dumps(cases, allow_nan=False))
    )
    detached(head, here)
    print(len(cases), "examples")


if __name__ == "__main__":
    build()
