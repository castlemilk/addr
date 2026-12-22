"""Show every changed review option with the original image and survey overlay."""

import json
import os
from pathlib import Path

from PIL import Image
from shapely import Polygon, from_wkt

from .freeze_join_review import CACHE, CHIPS, OUT, SETS, G, digest, read
from .review_wall_sections import data
from .score_join_review import check


def record(r, p, q, before, after, label, source, suffix=""):
    a, b = next(
        (a, b) for a, b in data(r["tile"]) if a["uid"] == r["uid"] and b["kind"] == r["kind"]
    )
    ref = from_wkt(b["reference"])
    base = from_wkt(a["p"])
    img = CHIPS / (a["uid"] + ".png")

    def outline(item, m):
        shape = Polygon(item["outline"]) if item else base
        assert abs(shape.intersection(ref).area / shape.union(ref).area - m["iou"]) < 1e-6
        assert abs(ref.difference(shape).area * G * G - m["missingM2"]) < 1e-4
        return list(shape.exterior.coords)

    with Image.open(img) as im:
        return dict(
            id=r["id"] + suffix,
            tile=r["tile"],
            group=r["group"],
            kind=r["kind"],
            size=list(im.size),
            path=os.path.relpath(img, OUT),
            ref=list(ref.exterior.coords),
            base=outline(p, before),
            outline=outline(q, after),
            before=before,
            after=after,
            label=label,
            source=source,
        )


def examples():
    check()
    extra = read(OUT / "alternatives.json")
    assert extra["source"] == digest(OUT / "sealed.json")
    shadow = read(CACHE / "shadows.json")
    cards = []
    for g in SETS:
        draws = read(OUT / (g + "-drawings.json"))
        alt = extra["groups"][g]["cases"]
        for r in read(CACHE / (g + "-results.json")):
            k = str(r["index"])
            if r["earlier"] != r["proposed"]:
                d = draws[k]
                assert d["uid"] == r["uid"]
                group = (
                    "Fresh roofs"
                    if g in ("abut", "offset")
                    else "Skipped sections"
                    if g == "wall"
                    else "Earlier tests"
                )
                src = "Intact control" if r["kind"] == "intact" else "Withheld section"
                cards.append(
                    record(r, d["earlier"], d["proposed"], r["earlier"], r["proposed"], group, src)
                )
            if k in alt:
                h = alt[k]
                assert h["uid"] == r["uid"]
                cards.append(
                    record(
                        r,
                        None if h["restore"] else h["prior"],
                        h["option"] or h["prior"],
                        h["before"],
                        h["after"],
                        "Follow-up",
                        "Retain prior" if h["restore"] else "Cover check",
                        "-detail",
                    )
                )
            if r["id"] == "F9EBB018":
                s = next(
                    t
                    for t in shadow
                    if t["group"] == g and t["index"] == r["index"] and t["mode"] == "step"
                )
                h = next(t for t in read(CACHE / (g + "-shadow.json"))[k] if t["mode"] == "step")
                cards.append(
                    record(
                        r,
                        h["before"],
                        h["after"],
                        s["before"],
                        s["after"],
                        "Shadow check",
                        "Straight eave",
                        "-detail",
                    )
                )
    ids = [c["id"] for c in cards]
    assert len(set(ids)) == len(ids)
    focus = [
        "1C92E41D",
        "1C92E41D-detail",
        "E6AAB4D5-C",
        "F9EBB018",
        "F9EBB018-detail",
        "3ED03C48",
        "52DF57F0",
        "52DF57F0-detail",
        "54907270-C",
        "922CFEE4-C",
        "319B518E",
        "3FBE0AAA",
        "4F7AF2FE",
    ]
    assert set(focus) <= set(ids)
    return sorted(cards, key=lambda r: focus.index(r["id"]) if r["id"] in focus else len(ids))


if __name__ == "__main__":
    cards = examples()
    template = Path(__file__).with_name("join_review.html").read_text()
    (OUT / "index.html").write_text(
        template.replace("__CASES__", json.dumps(cards, separators=(",", ":"), allow_nan=False))
    )
    print(len(cards), "verified comparisons")
